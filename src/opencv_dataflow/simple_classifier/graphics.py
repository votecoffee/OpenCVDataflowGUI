"""Bounded classification assessment charts; not source-image coordinates."""

import cv2
import numpy as np

from .model import image_pixels


def _text(image, text, point, *, width=590, scale=.55, color=(230, 234, 240)):
    # Hershey fonts support ASCII. Full labels remain in the numeric output
    # and Unicode Qt review title; never alter the model's labels.
    text = str(text).encode("ascii", errors="replace").decode("ascii")[:256]
    if cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > width:
        while text and cv2.getTextSize(
            text + "...", cv2.FONT_HERSHEY_SIMPLEX, scale, 1
        )[0][0] > width:
            text = text[:-1]
        text += "..."
    cv2.putText(image, text, point, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_assessment(image, prediction, limits=None):
    """Show the source and up to twenty ranked classes without hiding the part.

    Scores are the unchanged normalized model evidence, not calibrated
    confidence. This display uses its own grid; it is not a spatial overlay.
    """
    rows = prediction["probabilities"][:20]
    limits_space = 52 if limits is not None else 0
    height = max(480, 190 + 46 * len(rows) + limits_space)
    output = np.full((height, 1120, 3), (28, 25, 23), np.uint8)
    _text(output, "SimpleClassify | Ranked class scores", (22, 31), width=1080, scale=.7)
    _text(output, f"Winner: {prediction['label']}", (510, 65))
    _text(output, f"Score {prediction['score']:.2f}%   Confusion {prediction['confusion']:.2f}%",
          (510, 92))
    _text(output, "Lower confusion = greater separation from runner-up", (510, 116), scale=.47)
    if limits is not None:
        minimum = limits["minimum_winner_score_pct"]
        maximum = limits["maximum_confusion_pct"]
        _text(output, f"Limits: winner >= {minimum:g}%   confusion <= {maximum:g}%",
              (510, 144), scale=.47)
        passed = limits["meets_limits"]
        status = "Meets score limits" if passed else "Review: " + " / ".join(limits["reasons"])
        color = (100, 220, 155) if passed else (92, 177, 245)
        _text(output, status, (510, 166), scale=.47, color=color)
    pixels = image_pixels(image)
    scale = min(460 / pixels.shape[1], (height - 120) / pixels.shape[0])
    size = tuple(max(1, round(v * scale)) for v in pixels.shape[1::-1])
    thumbnail = cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)
    x, y = 22 + (460 - size[0]) // 2, 70 + (height - 120 - size[1]) // 2
    output[y:y + size[1], x:x + size[0]] = thumbnail
    _text(output, f"Input: {pixels.shape[1]} x {pixels.shape[0]} | display only",
          (22, height - 22), width=460, scale=.47)
    for index, row in enumerate(rows):
        top = 142 + limits_space + index * 46
        _text(output, f"{index + 1}. {row['label']}", (510, top), width=485)
        _text(output, f"{row['score']:.2f}%", (1005, top), width=100)
        cv2.rectangle(output, (510, top + 9), (1094, top + 17), (62, 57, 53), -1)
        length = round(584 * row["score"] / 100)
        if length:
            color = (100, 220, 155) if index == 0 else (210, 160, 80)
            cv2.rectangle(output, (510, top + 9), (509 + length, top + 17), color, -1)
    hidden = len(prediction["probabilities"]) - len(rows)
    footer = (f"Top {len(rows)} shown; {hidden} more in probabilities output" if hidden else
              "Class scores sum to 100%; scores are not calibrated confidence")
    _text(output, footer, (510, height - 22), scale=.44)
    return output


def draw_score_evidence(prediction, evidence):
    rows = prediction["probabilities"][:20]
    values = evidence["values"]
    votes = evidence["measure"] == "tree_votes"
    maximum = (sum(values.values()) if votes else max(values.values())) or 1
    chart = np.full((160 + 36 * len(rows), 1120, 3), (28, 25, 23), np.uint8)
    if votes:
        title = f"Tree votes | {maximum:,} total"
        subtitle = "Class score = 100 * class votes / total votes"
    else:
        title = "Nearest training descriptor by class"
        subtitle = (
            f"Mean standardized L1 distance | Smaller is closer | "
            f"Softmax temperature {evidence['temperature']:.6g}"
        )
    _text(chart, title, (22, 33), width=1070, scale=.72)
    _text(chart, subtitle, (22, 65), width=1070, scale=.52)
    left, right = 300, 958
    _text(chart, "0", (left, 91))
    _text(chart, f"{maximum:.6g}", (right - 46, 91), width=100)
    for index, row in enumerate(rows):
        top = 109 + index * 36
        label = row["label"]
        measure = values[label]
        _text(chart, f"{index + 1}. {label}", (22, top + 12), width=265)
        _text(chart, f"{measure:.7g}", (973, top + 12), width=133)
        cv2.rectangle(chart, (left, top), (right, top + 13), (62, 57, 53), -1)
        end = left + round((right - left) * measure / maximum)
        color = (100, 220, 155) if index == 0 else (210, 160, 80)
        if end > left:
            cv2.rectangle(chart, (left, top), (end, top + 13), color, -1)
    footer = f"{len(rows)} of {len(values)} classes shown. Full values are in the table and export."
    _text(chart, footer, (22, chart.shape[0] - 17), width=1060, scale=.47)
    return chart


def draw_score_limits(preview):
    """Plot retained scores on a common percentage grid."""
    chart = np.full((340, 680, 3), (28, 25, 23), np.uint8)
    left, top, right, bottom = 64, 69, 646, 270

    def point(score, confusion):
        return (left + round((right - left) * score / 100),
                bottom - round((bottom - top) * confusion / 100))

    minimum = preview["minimum_winner_score_pct"]
    maximum = preview["maximum_confusion_pct"]
    limit_x, limit_y = point(minimum, maximum)
    meets_color = (100, 220, 155)
    review_color = (92, 177, 245)
    cv2.rectangle(chart, (limit_x, limit_y), (right, bottom), (49, 66, 49), -1)
    for tick in (0, 25, 50, 75, 100):
        x, y = point(tick, tick)
        cv2.line(chart, (x, top), (x, bottom), (80, 72, 64), 1)
        cv2.line(chart, (left, y), (right, y), (80, 72, 64), 1)
        _text(chart, str(tick), (x - 8, bottom + 22), scale=.46)
        _text(chart, str(tick), (22, y + 5), scale=.46)
    cv2.line(chart, (limit_x, top), (limit_x, bottom), (212, 202, 190), 1)
    cv2.line(chart, (left, limit_y), (right, limit_y), (212, 202, 190), 1)
    for row in preview["captures"]:
        meets = row["meets_limits"]
        if meets is not None:
            center = point(row["score"], row["confusion"])
            color = meets_color if meets else review_color
            cv2.circle(chart, center, 5, color, -1, cv2.LINE_AA)
            cv2.circle(chart, center, 7, color, 1, cv2.LINE_AA)
    _text(chart, f"Winner >= {minimum:g}% and confusion <= {maximum:g}%",
          (20, 30), scale=.69)
    _text(chart, "Confusion (%)", (20, 54), scale=.49)
    _text(chart, "Shaded area meets both limits", (410, 54), width=245, scale=.47)
    _text(chart, "Winner score (%)", (270, 321), scale=.54)
    _text(chart, "Meets limits", (20, 320), scale=.49, color=meets_color)
    _text(chart, "Review", (138, 320), scale=.49, color=review_color)
    return chart
