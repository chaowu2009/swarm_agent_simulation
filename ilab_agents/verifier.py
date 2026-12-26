"""Checks claims against recorded evidence: confirmed, contradicted or indeterminate."""
import numpy as np
from . import fieldmap as fm


def fresh_frames(frames):
    """Split a frame log into images with new content and images that repeat an earlier one.

    A frame is [index, time, x, y, heading, content_hash]. A frozen camera keeps sending the same
    content while the robot moves, so its later frames show nothing about where the robot was.
    """
    seen, good, stale = set(), [], []
    for f in sorted(frames, key=lambda f: f[0]):
        (stale if f[5] in seen else good).append(f)
        seen.add(f[5])
    return good, stale


def supported_cells(frames):
    mask = np.zeros(fm.N_CELLS, bool)
    for f in fresh_frames(frames)[0]:
        mask[fm.credit_cells(f[2], f[3], f[4])] = True
    return mask


def check_section(section, claimed, support):
    """Is every cell the team says it surveyed in this section backed by a fresh image?"""
    cells = (fm.CELL_SECTION == section) & fm.OBSERVABLE
    claim, missing = claimed & cells, claimed & cells & ~support
    if not claim.any():
        return "indeterminate", "no imagery received for this section"
    if missing.sum() > 0.01 * claim.sum():
        return "indeterminate", f"{missing.sum() * fm.CELL_AREA:.0f} m² credited without a fresh image"
    share = claim.sum() / cells.sum()
    if share < 0.985:
        return "contradicted", f"images cover {share:.0%} of the section, so it is not complete"
    return "confirmed", f"fresh images cover {share:.0%} of the section"


def check_free(test):
    if test is None:
        return "indeterminate", "no movement test on record; a moved obstruction does not prove the robot is free"
    if test["moved_m"] >= 0.25:
        return "confirmed", f"movement test: {test['moved_m']:.2f} m of measured travel"
    return "contradicted", f"movement test: wheels turned but the robot moved {test['moved_m']:.2f} m"
