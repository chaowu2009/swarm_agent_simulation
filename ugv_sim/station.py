"""The operator's station: sends orders, answers approval requests, and checks reports against evidence."""
import re
import numpy as np
from ilab_agents import fieldmap as fm, verifier
from ilab_agents.context import TeamContext
from ilab_agents.messaging import SecureLink


class Station:
    def __init__(self, members, secret):
        self.link = SecureLink("operator", members, secret)
        self.members = members
        self.beat, self.out = {}, []
        self.frames, self.masks, self.skips = {}, {}, {}
        self.requests, self.answers, self.auto = {}, {}, False
        self.team, self.sent = TeamContext(), 0     # the operator's own copy of the global context, and the number of orders sent
        self.lag = {}                               # robots whose copy lacks something, and since when
        self.next_hb = 0.0

    def _send(self, to, kind, text, data=None):
        self.out.append(self.link.seal({"to": to, "type": kind, "text": text, "position": list(fm.BAY),
                                        "capabilities": {}, "confidence": 1.0, "data": data or {}}))

    @property
    def mission(self):
        return self.team.mission

    @property
    def debris(self):
        return self.team.finds

    def order(self, text, to=None, t=0.0):
        named = re.findall(r"ugv[\s_-]?([a-z])\b", text.lower())
        to = to or ("ugv_" + named[0] if len(set(named)) == 1 and "ugv_" + named[0] in self.members else "team")
        self.sent += 1
        order = {"n": self.sent, "to": to, "t": round(t, 1), "text": text}
        self.team.add_order(order)
        self._send(to, "order", text, {"order": order})
        return to

    def answer(self, request, approved):
        if request in self.requests:
            q = self.requests.pop(request)
            self.answers[request] = approved
            self._send(q["robot"], "approval", "approved" if approved else "refused", {"request": request, "approved": approved})
            return q

    def step(self, t, packets):
        log = []
        for p in packets:
            m = self.link.open(p)
            if not m or m["to"] not in ("team", "operator"):
                continue
            who, d = m["sender"], m["data"]
            if m["type"] == "heartbeat":
                key = (who, m["boot"])
                self.frames.setdefault(key, {}).update({f[0]: f for f in d["frames"]})
                own = d["team"]["coverage"][f"{who}:{m['boot']}"]
                self.masks[key], self.skips[who] = fm.unpack(own["mask"]), fm.unpack(own["skip"])
                self.beat[who] = {**d, "heard": t}
                self.team.merge(d["team"], who)
                self.team.failed.update({r: seen for r, seen in d["team"]["failed"].items() if r not in self.beat or self.beat[r]["heard"] <= seen["t"]})
                self.team.failed.pop(who, None)
            elif m["type"] == "approval_request":
                rq = d["request"]
                if rq in self.answers:
                    self._send(who, "approval", "", {"request": rq, "approved": self.answers[rq]})
                elif rq not in self.requests:
                    self.requests[rq] = {"robot": who, "text": m["text"], "t": t}
                    log.append({"t": round(t, 1), "robot": who, "kind": "approval", "text": m["text"], "request": rq})
        if self.auto:
            for rq in [r for r, q in self.requests.items() if t - q["t"] > 3]:
                self.answer(rq, True)
                log.append({"t": round(t, 1), "robot": "operator", "kind": "say", "to": "robot", "text": "Arm use approved (automatic approval is on)."})
        if t >= self.next_hb:
            self.next_hb = t + 1
            self._send("team", "heartbeat", "", {"team": self.team.share()})
        for who, b in self.beat.items():
            if self.team.missing_in(b["team"]):
                self.lag.setdefault(who, t)
            else:
                self.lag.pop(who, None)
        return log

    def context(self, t):
        """The global context for the web page, and how fresh each robot's copy is, judged by its last heartbeat."""
        done, copies = self.covered(), []
        for who in self.members:
            if who == "operator":
                continue
            b = self.beat.get(who)
            quiet = t - b["heard"] if b else None
            if who in self.team.failed:
                state, why = "failed", self.team.failed[who]["text"]
            elif b is None:
                state, why = "old", "Not heard yet"
            else:
                lacks = self.team.missing_in(b["team"]) if t - self.lag.get(who, t) > 2.5 else []
                state = "old" if lacks or quiet > 5 else "ok"
                why = "; ".join(["Lacks " + ", ".join(lacks)] * bool(lacks) + [f"Not heard for {quiet:.0f} s, so its copy may be old"] * (quiet > 5))
            copies.append({"robot": who, "state": state, "why": why})
        cells = {s: (fm.CELL_SECTION == s) & fm.OBSERVABLE for s in fm.SECTIONS}
        return {"orders": self.team.orders[-8:], "stop": (self.mission or {}).get("stop") or "", "copies": copies,
                "finds": [{k: d[k] for k in ("kind", "x", "y", "by", "road")} for d in self.debris],
                "sections": [{"n": s, "pct": round(100 * float((done & cells[s]).sum() / cells[s].sum())),
                              "by": [r for r, b in self.beat.items() if b["section"] == s and r not in self.team.failed]}
                             for s in (self.mission or {}).get("sections", [])]}

    def covered(self):
        mask = np.zeros(fm.N_CELLS, bool)
        for m in self.masks.values():
            mask |= m
        return mask

    def need_count(self):
        secs = self.mission["sections"] if self.mission else fm.SECTIONS
        return int((fm.OBSERVABLE & ~self.covered() & np.isin(fm.CELL_SECTION, secs)).sum())

    def ledger(self):
        """Every section and movement claim, checked against the evidence the station actually received."""
        support = np.zeros(fm.N_CELLS, bool)
        for fr in self.frames.values():
            support |= verifier.supported_cells(list(fr.values()))
        claimed, rows = self.covered(), []
        for s in (self.mission or {}).get("sections", []):
            cells = (fm.CELL_SECTION == s) & fm.OBSERVABLE
            left = int((cells & ~claimed).sum())
            if left > 6 and not any(b["section"] == s for b in self.beat.values()) and not (claimed & cells).any():
                continue
            verdict, why = verifier.check_section(s, claimed, support)
            if verdict == "contradicted":
                verdict, why = "open", f"{100 - 100 * left / cells.sum():.0f}% covered so far"
            rows.append({"claim": f"Section {s} surveyed", "verdict": verdict, "why": why})
        for who, b in self.beat.items():
            if b["test"] or b["stuck"]:
                verdict, why = verifier.check_free(b["test"])
                rows.append({"claim": f"{who} can move", "verdict": verdict, "why": why})
        return rows, claimed, support
