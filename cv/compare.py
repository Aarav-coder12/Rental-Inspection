"""Before/after image comparison.

Aligns the 'after' image to the 'before' image (ORB features + homography,
when enough matches exist), then highlights regions whose pixel appearance
differs. Differences can come from lighting, camera angle, moved objects or
people - NOT necessarily damage - and the output never states when or why a
change happened or who caused it.
"""
import cv2
import numpy as np

from cv.detector import load_image


def _align(before, after):
    g1 = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(2000)
    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 20 or len(k2) < 20:
        return after, None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d2, d1)
    matches = sorted(matches, key=lambda m: m.distance)[:150]
    if len(matches) < 15:
        return after, None
    src = np.float32([k2[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([k1[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    M, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if M is None or inliers is None or inliers.sum() < 12:
        return after, None
    h, w = before.shape[:2]
    warped = cv2.warpPerspective(after, M, (w, h))
    valid = cv2.warpPerspective(np.full(after.shape[:2], 255, np.uint8), M, (w, h))
    valid = cv2.erode(valid, np.ones((9, 9), np.uint8))
    return warped, valid


def compare_images(before_path, after_path, out_path):
    before = load_image(before_path, 960)
    after = load_image(after_path, 960)
    after = cv2.resize(after, (before.shape[1], before.shape[0]))
    aligned, valid = _align(before, after)
    was_aligned = valid is not None

    b = cv2.GaussianBlur(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), (7, 7), 0)
    a = cv2.GaussianBlur(cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY), (7, 7), 0)
    # Normalise brightness so a simple lighting change is not flagged everywhere.
    a = cv2.convertScaleAbs(a, alpha=1, beta=float(b.mean() - a.mean()))
    diff = cv2.absdiff(b, a)
    _, mask = cv2.threshold(diff, 35, 255, cv2.THRESH_BINARY)
    if was_aligned:  # ignore black borders introduced by warping
        mask = cv2.bitwise_and(mask, valid)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    total = mask.shape[0] * mask.shape[1]
    regions = []
    overlay = aligned.copy()
    for c in contours:
        if cv2.contourArea(c) / total < 0.004:
            continue
        x, y, w, h = cv2.boundingRect(c)
        regions.append((x, y, w, h))
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 200, 255), 3)
    change_percent = round(100.0 * float(np.count_nonzero(mask)) / total, 2)
    cv2.imwrite(out_path, overlay)
    return {"change_percent": change_percent, "regions": regions, "aligned": was_aligned}
