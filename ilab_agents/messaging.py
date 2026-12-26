"""Teammate messages: plain language inside a small envelope, signed and encrypted.

This follows the proposal's SROS 2 design in miniature: each member has its own Ed25519 identity,
the payload is AES-256-GCM encrypted with a team key, and replayed messages are refused. Keys come
from one shared demo secret, which is fine for a simulator and not for a real robot.
"""
import base64
import hashlib
import json
import struct
from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


def _derive(secret, label):
    return hashlib.blake2b(label.encode(), key=secret.encode()[:64], digest_size=32).digest()


class SecureLink:
    def __init__(self, me, members, secret, boot=0):
        self.me, self.boot, self.seq, self.rejected = me, boot, 0, 0
        self._key = AESGCM(_derive(secret, "team"))
        self._sign = Ed25519PrivateKey.from_private_bytes(_derive(secret, "id:" + me))
        self._pub = {m: Ed25519PrivateKey.from_private_bytes(_derive(secret, "id:" + m)).public_key()
                     for m in members}
        self._last = {}

    def seal(self, body):
        """body: {to, type, text, position, capabilities, confidence, data}"""
        self.seq += 1
        nonce = hashlib.blake2b(f"{self.me}:{self.boot}".encode(), digest_size=8).digest() + struct.pack(">I", self.seq)
        plain = json.dumps({**body, "sender": self.me, "boot": self.boot, "seq": self.seq}).encode()
        sig = self._sign.sign(plain)
        blob = nonce + self._key.encrypt(nonce, sig + plain, self.me.encode())
        return {"from": self.me, "blob": base64.b64encode(blob).decode()}

    def open(self, packet):
        """The verified message, or None if it is forged, altered or replayed."""
        try:
            raw, sender = base64.b64decode(packet["blob"]), packet["from"]
            data = self._key.decrypt(raw[:12], raw[12:], sender.encode())
            self._pub[sender].verify(data[:64], data[64:])
            msg = json.loads(data[64:])
            stamp = (msg["boot"], msg["seq"])
            if msg["sender"] != sender or stamp <= self._last.get(sender, (-1, -1)):
                raise ValueError
            self._last[sender] = stamp
            return msg
        except (InvalidTag, InvalidSignature, KeyError, ValueError, TypeError):
            self.rejected += 1
            return None
