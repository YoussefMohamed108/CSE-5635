"""Bubble-Sheet Exam Grader: core pipeline.

Baseline pipeline (variant ``standard``):
    1. find the 4 corner markers      solid black squares: threshold, contours, keep 4-sided, solid,
                                       square blobs; the 4 largest are the markers
    2. homography rectify             map the marker centres onto their known template positions
                                       (cv2.getPerspectiveTransform) and warp the photo onto the template
    3. ink density                    1 - pixel / local paper brightness (paper found by a morphological
                                       closing), so a lamp on one side does not make half the sheet "ink"
    4. bubble fill ratio              mean ink density inside the inner 75% of each bubble; the printed
                                       outline stays outside and the light printed letter adds ~0.02
    5. score vs key                   the fullest bubble per question is the answer; nearly empty = blank

Why fixed bubble positions instead of finding bubble contours: after step 2 the sheet *is* the
template, so every bubble centre is known to a pixel or two. Contour search would also find letters,
numbers and smudges, and merges a filled bubble with a stray pen stroke.

Variations (``params["variant"]``):
    standard   baseline above: always picks the fullest bubble, so a double mark is silently guessed.
    review     Classifies every question as answered / blank / double / faint using two thresholds and
               does not score double or faint ones; it lists them for a human to check.
    analytics  Grades a batch of sheets and builds item analysis: facility (share correct) and
               discrimination (top 27% minus bottom 27%) per question, plus a question x choice heat-map
               that shows which wrong option attracted students (a sign of a misleading distractor).

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from cvkit import CVResult

from .template import (BUBBLE_R, CHOICES, DEFAULT_KEY, MARKER_CENTRES, N_QUESTIONS, SHEET_H, SHEET_W,
                       bubble_centre)

VARIANTS = ["standard", "review", "analytics"]
DEFAULT_PARAMS: dict[str, Any] = {
    "variant": VARIANTS[0],
    "key": DEFAULT_KEY,
    "filled": 0.5,  # mean ink density above this = a deliberate mark (a firm pen mark is ~0.8)
    "faint": 0.15,  # between faint and filled = unclear (light pencil, half-erased)
}
MAX_OVERLAYS = 4  # graded sheet images returned for a batch


# --------------------------------------------------------------------------- 1-2. markers + rectify
def order_corners(pts: np.ndarray) -> np.ndarray:
    """TL, TR, BR, BL: TL has the smallest x+y, BR the largest; TR the smallest y-x, BL the largest."""
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


def find_markers(img: np.ndarray) -> np.ndarray:
    """Centres of the 4 black corner squares, ordered TL, TR, BR, BL. Raises ValueError if not found."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    block = max(31, (min(gray.shape) // 15) | 1)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 25)
    # RETR_LIST, not RETR_EXTERNAL: a dark desk around the page forms one huge outer contour that
    # would otherwise hide every marker inside it
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    max_area = 0.01 * gray.size  # a marker is small; this rejects the page/desk outline
    candidates = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 0.0002 * gray.size or area > max_area:
            continue
        approx = cv2.approxPolyDP(c, 0.06 * cv2.arcLength(c, True), True)
        (_, _), (w, h), _ = cv2.minAreaRect(c)
        solidity = area / max(w * h, 1)
        if len(approx) == 4 and 0.5 < w / max(h, 1) < 2.0 and solidity > 0.82:
            m = cv2.moments(c)
            candidates.append((area, (m["m10"] / m["m00"], m["m01"] / m["m00"])))
    if len(candidates) < 4:
        raise ValueError(f"Found {len(candidates)} of the 4 black corner markers; keep all four in the photo.")
    # the markers are the 4 biggest solid squares (filled bubbles are round, so they fail the 4-corner test)
    best = sorted(candidates, key=lambda t: -t[0])[:4]
    return order_corners(np.float32([p for _, p in best]))


def rectify(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Warp the photo onto the template canvas. Returns (rectified sheet, marker centres in the photo)."""
    markers = find_markers(img)
    H = cv2.getPerspectiveTransform(markers, MARKER_CENTRES)
    return cv2.warpPerspective(img, H, (SHEET_W, SHEET_H), flags=cv2.INTER_LINEAR), markers


# --------------------------------------------------------------------------- 3-4. read the bubbles
def ink_darkness(sheet: np.ndarray) -> np.ndarray:
    """Per-pixel ink density in [0, 1]: 0 = bare paper, ~0.85 = a firm pen mark.

    The paper brightness is estimated locally with a morphological *closing* (dilate then erode with a
    41x41 kernel), which paints over every mark smaller than the kernel and leaves the lighting
    gradient. Dividing by it makes a mark equally dark under the lamp and in the shadow, and unlike a
    binary threshold it keeps the difference between a firm mark and a light pencil mark.
    """
    gray = cv2.cvtColor(sheet, cv2.COLOR_BGR2GRAY).astype(np.float32)
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (41, 41)))
    return np.clip(1.0 - gray / np.maximum(paper, 1.0), 0.0, 1.0)


def fill_ratios(sheet: np.ndarray) -> np.ndarray:
    """(N_QUESTIONS, 5) array: mean ink density inside the inner 75% of each bubble.

    The inner 75% leaves out the printed outline; the light printed letter adds only ~0.02.
    """
    dark = ink_darkness(sheet)
    r = int(0.75 * BUBBLE_R)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disc = (xx ** 2 + yy ** 2) <= r * r
    out = np.zeros((N_QUESTIONS, len(CHOICES)), np.float32)
    for q in range(N_QUESTIONS):
        for c in range(len(CHOICES)):
            x, y = bubble_centre(q, c)
            out[q, c] = dark[y - r:y + r + 1, x - r:x + r + 1][disc].mean()
    return out


def read_answers(fills: np.ndarray, params: dict[str, Any], strict: bool) -> tuple[list[str], list[str]]:
    """Return (answers, status per question).

    standard (strict=False): answer = fullest bubble if it passes the faint threshold, else blank.
    review   (strict=True):  status is 'ok', 'blank', 'double' (2+ filled) or 'faint' (only an unclear
                             mark); only 'ok' questions get an answer.
    """
    answers, status = [], []
    for row in fills:
        best = int(np.argmax(row))
        n_filled = int((row > params["filled"]).sum())
        if not strict:
            answers.append(CHOICES[best] if row[best] > params["faint"] else "")
            status.append("ok" if answers[-1] else "blank")
            continue
        if n_filled >= 2:
            answers.append(""), status.append("double")
        elif n_filled == 1:
            answers.append(CHOICES[best]), status.append("ok")
        elif row[best] > params["faint"]:
            answers.append(""), status.append("faint")
        else:
            answers.append(""), status.append("blank")
    return answers, status


def grade(answers: list[str], key: str) -> list[bool]:
    return [a == k for a, k in zip(answers, key)]


# --------------------------------------------------------------------------- drawing
STATUS_COLOURS = {"double": (0, 140, 255), "faint": (0, 200, 255)}


def draw_sheet(sheet: np.ndarray, answers: list[str], status: list[str], key: str, score: str) -> np.ndarray:
    out = sheet.copy()
    for q in range(N_QUESTIONS):
        k = CHOICES.index(key[q])
        kx, ky = bubble_centre(q, k)
        if status[q] in STATUS_COLOURS:
            x0, y0 = bubble_centre(q, 0)
            x4, _ = bubble_centre(q, len(CHOICES) - 1)
            cv2.rectangle(out, (x0 - 22, y0 - 22), (x4 + 22, y0 + 22), STATUS_COLOURS[status[q]], 3)
            cv2.putText(out, status[q].upper(), (x4 + 26, y0 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        STATUS_COLOURS[status[q]], 2)
            continue
        if answers[q] == key[q]:
            cv2.circle(out, (kx, ky), BUBBLE_R + 4, (0, 170, 0), 3)  # correct: green ring
        else:
            cv2.circle(out, (kx, ky), BUBBLE_R + 4, (0, 170, 0), 1)  # thin ring shows the right answer
            if answers[q]:
                ax, ay = bubble_centre(q, CHOICES.index(answers[q]))
                cv2.circle(out, (ax, ay), BUBBLE_R + 4, (0, 0, 230), 3)  # wrong pick: red ring
    cv2.putText(out, score, (130, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 200), 2, cv2.LINE_AA)
    return out


def heatmap_image(choice_share: np.ndarray, key: str, facility: np.ndarray, discrimination: np.ndarray) -> np.ndarray:
    """Question x choice heat-map (share of students choosing each option) + facility/discrimination."""
    cell, left, top = 34, 60, 50
    w = left + cell * len(CHOICES) + 230
    h = top + cell * N_QUESTIONS + 20
    img = np.full((h, w, 3), 255, np.uint8)
    for c, letter in enumerate(CHOICES):
        cv2.putText(img, letter, (left + c * cell + 11, top - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.putText(img, "facility  discr.", (left + cell * len(CHOICES) + 15, top - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 0, 0), 1)
    colours = cv2.applyColorMap(np.uint8(np.clip(choice_share, 0, 1) * 255), cv2.COLORMAP_INFERNO)
    for q in range(N_QUESTIONS):
        y = top + q * cell
        cv2.putText(img, f"Q{q + 1}", (8, y + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        for c in range(len(CHOICES)):
            x = left + c * cell
            cv2.rectangle(img, (x, y), (x + cell - 2, y + cell - 2), tuple(int(v) for v in colours[q, c]), -1)
            if key[q] == CHOICES[c]:
                cv2.rectangle(img, (x, y), (x + cell - 2, y + cell - 2), (0, 200, 0), 3)
        bx = left + cell * len(CHOICES) + 15
        f, d = float(facility[q]), float(discrimination[q])
        cv2.rectangle(img, (bx, y + 8), (bx + int(80 * f), y + cell - 10), (0, 160, 0) if f >= 0.3 else (0, 0, 220), -1)
        cv2.putText(img, f"{f:.2f}", (bx + 84, y + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cv2.putText(img, f"{d:+.2f}", (bx + 140, y + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 220) if d < 0.2 else (0, 0, 0), 1)
    return img


def item_analysis(all_answers: list[list[str]], key: str) -> dict[str, np.ndarray]:
    """Facility, discrimination and choice shares for a batch.

    facility        p = share of students who got the question right (0.3-0.9 is a healthy range)
    discrimination  D = p(top 27% by total score) - p(bottom 27%); D < 0.2 means the question does not
                    separate strong from weak students (ambiguous wording or a wrong key)
    """
    correct = np.array([grade(a, key) for a in all_answers], np.float32)  # students x questions
    totals = correct.sum(axis=1)
    n = len(all_answers)
    k = max(1, int(round(0.27 * n)))
    order = np.argsort(totals)
    low, high = order[:k], order[-k:]
    share = np.zeros((N_QUESTIONS, len(CHOICES)), np.float32)
    for a in all_answers:
        for q, letter in enumerate(a):
            if letter:
                share[q, CHOICES.index(letter)] += 1 / n
    return {
        "facility": correct.mean(axis=0),
        "discrimination": correct[high].mean(axis=0) - correct[low].mean(axis=0),
        "share": share,
        "totals": totals,
    }


# --------------------------------------------------------------------------- entry point
def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Grade one or more photographed bubble sheets against params['key']."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    key = str(params["key"]).strip().upper()
    if len(key) != N_QUESTIONS or any(c not in CHOICES for c in key):
        raise ValueError(f"key must be {N_QUESTIONS} letters from {CHOICES}")

    strict = params["variant"] == "review"
    sheets, all_answers, all_status, scores = [], [], [], []
    for img in images:
        sheet, _ = rectify(img)
        answers, status = read_answers(fill_ratios(sheet), params, strict)
        correct = sum(grade(answers, key))
        flagged = sum(s in ("double", "faint") for s in status)
        score = f"{correct}/{N_QUESTIONS}" + (f" (+{flagged} to review)" if flagged else "")
        sheets.append(draw_sheet(sheet, answers, status, key, score))
        all_answers.append(answers)
        all_status.append(status)
        scores.append(correct)

    images_out = [(f"Sheet {i + 1}" if len(sheets) > 1 else "Graded sheet", s) for i, s in enumerate(sheets[:MAX_OVERLAYS])]
    metrics: dict[str, Any] = {"variant": params["variant"], "sheets": len(images)}
    if len(images) == 1:
        metrics["score"] = f"{scores[0]}/{N_QUESTIONS}"
        metrics["percent"] = round(100 * scores[0] / N_QUESTIONS, 1)
    else:
        metrics["scores"] = ", ".join(str(s) for s in scores)
        metrics["mean_score"] = round(float(np.mean(scores)), 2)

    if strict:
        for status_name in ("double", "faint", "blank"):
            qs = [f"S{i + 1}:Q{q + 1}" if len(images) > 1 else f"Q{q + 1}"
                  for i, st in enumerate(all_status) for q, s in enumerate(st) if s == status_name]
            metrics[f"{status_name}_marks"] = ", ".join(qs) if qs else "none"
        notes = "Double and faint marks are not scored; check them by hand."
    else:
        notes = f"Graded {len(images)} sheet(s) against the key."

    if params["variant"] == "analytics":
        ia = item_analysis(all_answers, key)
        images_out.insert(0, ("Item analysis heat-map", heatmap_image(ia["share"], key, ia["facility"],
                                                                      ia["discrimination"])))
        hardest = np.argsort(ia["facility"])[:3]
        metrics["hardest_questions"] = ", ".join(f"Q{q + 1} ({ia['facility'][q]:.0%})" for q in hardest)
        weak = [f"Q{q + 1}" for q in range(N_QUESTIONS) if ia["discrimination"][q] < 0.2]
        metrics["low_discrimination"] = ", ".join(weak) if weak else "none"
        notes = ("Item analysis needs a batch: upload several sheets." if len(images) < 5
                 else f"Item analysis over {len(images)} sheets.")
    return CVResult(images=images_out, metrics=metrics, notes=notes)
