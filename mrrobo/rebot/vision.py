"""Handwritten tabletop recognition for the Rigd policy. Input is overhead RGB only."""

from dataclasses import dataclass

import numpy as np

from .calibration import CAMERAS, FOOT_HALF_X, FOOT_HALF_Y, LAYOUT

TASKS = {
    "yellow_block_on_red_block": (("yellow_block",), "red_block"),
    "banana_on_plate": (("banana",), "plate"),
    "banana_in_bowl": (("banana",), "bowl"),
    "banana_then_rubiks_cube": (("banana", "cube"), "bowl"),
    "bowl_in_bin": (("bowl",), "bin"),
    "canned_food_in_bin": (("tuna",), "bin"),
    "bbq_sauce_in_bin": (("bbq", "bbq"), "bin"),
    "big_pumpkin_in_bin": (("pumpkin",), "bin"),
    "butter_above_raisin": (("butter",), "raisin"),
    "clamp_in_right_bin": (("clamp",), "right_bin"),
    "clutter_plastic": (("white_bottle", "milk_jug", "utility_jug"), "bin"),
    "clutter_pumpkin": (("pumpkin", "pumpkin"), "bin"),
    "coffee_pot_in_bin": (("coffee_pot",), "bin"),
    "condiments_in_bin": (("mustard", "ranch", "bbq", "bbq"), "bin"),
    "food_packing_1_boxes": (("cheez_it",), "bin"),
    "food_packing_1_cans": (("soup",), "bin"),
    "larger_object_raisin_box_in_bin": (("raisin",), "bin"),
    "marker_in_mug": (("marker",), "mug"),
    "mustard_above_raisin": (("mustard",), "raisin"),
    "mustard_in_left_bin": (("mustard",), "left_bin"),
    "mustard_in_right_bin": (("mustard",), "right_bin"),
    "cartons_in_bin": (("milk", "juice"), "bin"),
    "food_packing_2_boxes": (("jello", "macaroni"), "bin"),
    "mouse_on_keyboard": (("mouse",), "keyboard"),
    "onion_on_plate": (("onion",), "plate"),
    "orange_in_wooden_bowl": (("orange",), "wooden_bowl"),
    "smartphone_in_bin": (("phone",), "bin"),
    "throw_away_apple": (("apple",), "pail"),
    "toy_in_bin": (("lizard",), "bin"),
}


@dataclass(frozen=True)
class Transfer:
    name: str
    pick: tuple
    place: tuple
    heading: float
    clearance: float


def table_xy(u, v, height):
    """Intersect the calibrated overhead ray with a plane at estimated height."""
    x, y, z = CAMERAS[0][0]
    scale = (z - height) / 1400.0
    return float(x + (360 - v) * scale), float(y + (640 - u) * scale)


# Approximate dimensions in metres, estimated from the visible silhouettes and
# side views. First value is the plane of the detected feature (lid, rim, etc.),
# second is the desired height of the centre of the pads.
HEIGHTS = {
    "yellow_block": (0.045, 0.030),
    "red_block": (0.045, 0.030),
    "banana": (0.025, 0.027),
    "bowl": (0.06, 0.033),
    "mug": (0.095, 0.05),
    "cube": (0.055, 0.034),
    "tuna": (0.035, 0.028),
    "soup": (0.10, 0.062),
    "milk": (0.19, 0.153),
    "juice": (0.18, 0.143),
    "jello": (0.032, 0.026),
    "macaroni": (0.17, 0.134),
    "cheez_it": (0.20, 0.165),
    "apple": (0.06, 0.034),
    "marker": (0.01, 0.024),
    "phone": (0.012, 0.023),
    "mouse": (0.04, 0.037),
    "keyboard": (0.035, 0.026),
    "lizard": (0.055, 0.058),
    "coffee_pot": (0.14, 0.105),
    "clamp": (0.03, 0.026),
    "bbq": (0.175, 0.14),
    "mustard": (0.15, 0.14),
    "ranch": (0.17, 0.111),
    "raisin": (0.045, 0.048),
    "butter": (0.05, 0.032),
    "pumpkin": (0.084, 0.049),
    "onion": (0.065, 0.042),
    "orange": (0.065, 0.04),
    "white_bottle": (0.105, 0.054),
    "milk_jug": (0.17, 0.135),
    # The grey contour spans the jug's shoulder below the narrow neck.
    "utility_jug": (0.085, 0.083),
}


class Table:
    def __init__(self, rgb):
        import cv2

        if rgb.shape != (720, 1280, 3) or rgb.dtype != np.uint8:
            raise ValueError("expected calibrated 1280x720 RGB")
        self.h, self.s, self.v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
        self.grey = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (7, 7), 1.6)
        self.red = ((self.h < 7) | (self.h > 168)) & (self.s > 90) & (self.v > 55)
        self.yellow = (self.h > 20) & (self.h < 39) & (self.s > 125) & (self.v > 120)

    def blobs(self, mask, minimum=300, close=7, opening=0):
        import cv2

        a = mask.astype("uint8")
        # Crop to the calibrated table, excluding the robot bases.
        a[:, :175] = a[:, 1105:] = a[:31] = a[680:] = 0
        # Project the front edge of each 140 x 200 mm mounting foot.
        cx, cy, z = CAMERAS[0][0]
        for bx, by, bz in LAYOUT.bases:
            scale = 1400 / (z - bz)
            u = round(640 + (cy - by) * scale)
            v = round(360 + (cx - bx - FOOT_HALF_X) * scale)
            half = round((FOOT_HALF_Y + 0.01) * scale)
            a[v - 4 :, u - half : u + half] = 0
        a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
        if opening:
            a = cv2.morphologyEx(
                a, cv2.MORPH_OPEN, np.ones((opening, opening), np.uint8)
            )
        contours, _ = cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [
            c
            for c in sorted(contours, key=cv2.contourArea, reverse=True)
            if cv2.contourArea(c) >= minimum
        ]

    def circles(self, lo, hi):
        import cv2

        circles = cv2.HoughCircles(
            self.grey,
            cv2.HOUGH_GRADIENT,
            1.3,
            lo * 1.7,
            param1=40,
            param2=32,
            minRadius=lo,
            maxRadius=hi,
        )
        if circles is not None:
            for u, v, r in np.rint(circles[0]).astype(int):
                if 175 < u < 1105 and 30 < v < 650:
                    yield u, v, r

    def blocked_side(self, job):
        """Locate the side of the carton obstructed by a bin rim."""
        import cv2

        axis = np.array([np.cos(job.heading), np.sin(job.heading)])
        cx, cy, z = CAMERAS[0][0]
        scale = 1400 / (z - 0.12)
        for rim in self.blobs((self.s < 52) & (self.v < 211), 26000, 11, 39):
            for direction in (axis, -axis):
                x, y = job.pick[:2] + 0.068 * direction
                uv = (640 + (cy - y) * scale, 360 + (cx - x) * scale)
                if cv2.pointPolygonTest(rim, uv, False) >= 0:
                    return direction
        return None

    def bin_pose(self, name):
        import cv2

        # Find broad neutral regions. On dark tables the rim can have
        # stronger contrast than the floor, so also try a brighter threshold.
        candidates = []
        blue = (self.h > 98) & (self.h < 128) & (self.s > 95) & (self.v > 35)
        for contour in self.blobs(blue, 30000):
            (u, y), (w, h), angle = cv2.minAreaRect(contour)
            if 180 < min(w, h) and max(w, h) < 440:
                theta = np.deg2rad((angle + (90 if h > w else 0)) % 180)
                # Convert image (du, dv) to table (-dv, -du), pointing forward.
                axis = (np.sin(theta), np.cos(theta))
                candidates.append((w * h, u, y, axis))
        for low in (0, 42, 68, 95):
            mask = (self.s < 52) & (self.v > low) & (self.v < 211)
            for c in self.blobs(mask, 26000, 11, 39):
                u, v, w, h = cv2.boundingRect(c)
                if 185 < w < 530 and 195 < h < 620:
                    # Discount shadows, clipped regions around the table boundary
                    # and loose outlines of several neighbouring objects.
                    fill = cv2.contourArea(c) / (w * h)
                    score = w * h * fill**3
                    if u <= 175 or u + w >= 1105:
                        score *= 0.25
                    candidates.append(
                        (score, u + w / 2, v + h / 2, (1, 0) if h >= w else (0, 1))
                    )
        if not candidates:
            raise ValueError("no bin rim visible")
        if name != "bin":
            centres = [row[1] for row in candidates]
            leftmost, rightmost = min(centres), max(centres)
            if rightmost - leftmost < 140:
                raise ValueError("cannot distinguish the two bins")
            side = leftmost if name == "left_bin" else rightmost
            candidates = [row for row in candidates if abs(row[1] - side) < 90]
        _, u, v, axis = max(candidates)
        return table_xy(u, v, 0.12), np.array(axis)

    def destination(self, name):
        if name in ("pail", "mug", "wooden_bowl", "plate"):
            lo, hi, z = {
                "pail": (75, 104, 0.2),
                "mug": (39, 52, 0.095),
                "wooden_bowl": (122, 155, 0.08),
                "plate": (137, 172, 0.025),
            }[name]
            for u, v, r in self.circles(lo, hi):
                if name in ("pail", "mug", "plate") and self.s[v, u] > 75:
                    continue
                if name == "wooden_bowl" and self.s[v, u] < 45:
                    continue
                return table_xy(u, v, z)
            raise ValueError(f"no circular rim for {name}")
        return self.locate(name)[0]

    def pumpkin(self, index):
        import cv2

        # A dark stem surrounded by orange flesh. Compare the outer ring
        # to tell the two sizes apart, even when the lobes break the rim.
        hits = []
        angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        for stem in self.blobs(self.v < 98, 30, 6):
            (u, y), radius = cv2.minEnclosingCircle(stem)
            if not 4 < radius < 22 or not 45 < y < 675:
                continue
            px = (u + np.outer([20, 30, 39], np.cos(angles))).astype(int)
            py = (y + np.outer([20, 30, 39], np.sin(angles))).astype(int)
            hue, sat, val = self.h[py, px], self.s[py, px], self.v[py, px]
            if (
                np.mean(
                    (hue[:2] > 5) & (hue[:2] < 22) & (sat[:2] > 126) & (val[:2] > 89)
                )
                < 0.79
            ):
                continue
            if val[0].mean() > 163 and sat[0].mean() > 130:
                hits.append((sat[-1].mean(), u, y))
        if len(hits) <= index:
            raise ValueError("missing pumpkin stem")
        _, u, y = sorted(hits, reverse=True)[index]
        return table_xy(u, y, HEIGHTS["pumpkin"][0]), 0.0

    def bottle(self, name):
        import cv2

        # The little white packer and the big dark jug both have white
        # caps. Compare the shoulder below the lid to distinguish them.
        candidates = []
        for u, y, r in self.circles(15, 25):
            if self.s[y, u] > 45 or self.v[y, u] < 170:
                continue
            a = np.linspace(0, 2 * np.pi, 48)
            ids = (y + 26 * np.sin(a)).astype(int), (u + 26 * np.cos(a)).astype(int)
            candidates.append((float(np.mean(self.v[ids])), u, y))
        if len(candidates) < 2:
            raise ValueError("cannot distinguish both bottle caps")
        if name == "utility_jug":
            contours = self.blobs((self.s < 49) & (self.v > 80) & (self.v < 187), 800)
            for c in contours:
                (u, y), (w, d), _ = cv2.minAreaRect(c)
                if (
                    51 < min(w, d)
                    and max(w, d) < 90
                    and all(np.hypot(u - x, y - v) > 52 for _, x, v in candidates)
                ):
                    return table_xy(u, y, HEIGHTS[name][0]), 0.0
            raise ValueError("no silver jug")
        _, u, y = (max if name == "white_bottle" else min)(candidates)
        return table_xy(u, y, HEIGHTS[name][0]), 0.0

    def locate(self, name, index=0):
        import cv2

        h, s, v = self.h, self.s, self.v
        height = HEIGHTS[name][0]
        if name == "pumpkin":
            return self.pumpkin(index)
        if name in ("white_bottle", "milk_jug", "utility_jug"):
            return self.bottle(name)
        if name == "orange":
            # Wood grain can move a fitted circle several pixels off the
            # fruit. Use the compact, saturated region around the peel.
            peel = (h >= 12) & (h <= 23) & (s > 163) & (v > 150)
            for contour in self.blobs(peel, 2100, 9, 9):
                _, _, width, length = cv2.boundingRect(contour)
                if 55 < min(width, length) and max(width, length) < 95:
                    m = cv2.moments(contour)
                    return table_xy(
                        m["m10"] / m["m00"], m["m01"] / m["m00"], height
                    ), 0.0
            raise ValueError("no orange visible")
        if name in ("tuna", "coffee_pot", "bbq", "ranch", "soup"):
            lo, hi = {"tuna": (27, 35), "coffee_pot": (36, 46), "soup": (27, 36)}.get(
                name, (15, 25)
            )
            hits = []
            for u, y, r in self.circles(lo, hi):
                hue, sat, value = np.median(
                    np.stack([f[y - 7 : y + 7, u - 7 : u + 7] for f in (h, s, v)]),
                    axis=(1, 2),
                )
                if name == "bbq" and not (
                    (hue < 12 or hue > 171) and sat > 78 and value > 85
                ):
                    continue
                if name == "ranch" and not (48 < hue < 90 and sat > 50):
                    continue
                if name in ("tuna", "coffee_pot") and not (
                    85 < hue < 169 and sat < 75 and 40 < value < 175
                ):
                    continue
                if name == "soup" and sat > 110:
                    continue
                hits.append((u, y))
            if name == "bbq":
                # Keep the right bottle first even if both Hough scores tie.
                hits.sort(reverse=True)
            if len(hits) > index:
                u, y = hits[index]
                heading = 0.0
                if name == "bbq":
                    # A neighbouring red bowl can catch the open finger.
                    # Check the two projected pad footprints beside the cap.
                    for v_pad in (y - 56, y + 56):
                        if (
                            18 <= v_pad < 702
                            and self.red[
                                v_pad - 18 : v_pad + 18, u - 16 : u + 16
                            ].mean()
                            > 0.25
                        ):
                            heading = np.pi / 2
                return table_xy(u, y, height), heading
            raise ValueError(f"no lid visible for {name} #{index + 1}")

        minimum = 450
        if name in ("yellow_block", "banana", "mustard"):
            mask = self.yellow
        elif name in (
            "jello",
            "macaroni",
            "milk",
            "cheez_it",
            "butter",
            "onion",
            "bowl",
        ):
            mask = self.red
        elif name == "cube":
            mask = v < 95  # black grid between the coloured stickers
        elif name == "clamp":
            mask = v < 75
        elif name == "lizard":
            mask = (h > 29) & (h < 80) & (s > 48) & (v > 30)
        elif name == "red_block":
            mask = self.red & (s > 165)
        elif name == "marker":
            mask = (s < 64) & (v > 120)
        elif name == "mouse":
            # Separate the curved mouse from a phone it may roll against.
            mask = (s < 66) & (v < 145)
        elif name in ("keyboard", "phone"):
            mask = v < 85
        elif name == "juice":
            mask = self.yellow | ((h < 15) & (s > 170) & (v > 165))
        elif name == "raisin":
            mask = self.red | ((h > 90) & (s > 52)) | ((h > 32) & (h < 78) & (s > 65))
        elif name == "apple":
            mask = self.red | self.yellow
        else:
            raise ValueError(f"unknown class {name}")
        contours = (
            self.blobs(mask, minimum, 1, 11)
            if name == "mouse"
            else self.blobs(mask, minimum, 11)
        )
        rects = [cv2.minAreaRect(c) for c in contours]
        if name == "mouse":
            # If the mouse rolled into the phone, their silhouettes join.
            # The phone is a long rectangle. The mouse extends farther
            # across the short axis and occupies one end of the component.
            for c, ((u, y), (w, d), angle) in zip(contours, rects):
                if not (84 < min(w, d) < 125 and 182 < max(w, d) < 232):
                    continue
                theta = np.deg2rad(angle + (90 if d > w else 0))
                axis = np.array([np.cos(theta), np.sin(theta)])
                uv = c[:, 0] - [u, y]
                along = uv @ axis
                across = uv @ np.array([-axis[1], axis[0]])
                for sign in (-1, 1):
                    far = across[sign * along > max(w, d) / 2 - 58]
                    near = across[sign * along < -max(w, d) / 2 + 58]
                    if (
                        far.size
                        and near.size
                        and np.ptp(far) > 84
                        and 53 < np.ptp(near) < 78
                    ):
                        xy = np.array([u, y]) + sign * (max(w, d) / 2 - 31) * axis
                        return table_xy(*xy, height), float(np.pi / 2 - theta)

        def match(rect):
            _, size, _ = rect
            w, l = sorted(size)
            if name == "clamp":
                return 105 < w < 195 and 157 < l < 235
            if name == "lizard":
                return 36 < w < 90 and 144 < l < 268
            if name == "butter":
                return 16 < w < 57 and 76 < l < 120
            if name == "raisin":
                return 62 < w < 102 and 92 < l < 142
            if name == "cube":
                return 36 < w < 85 and l < 92
            if name == "onion":
                return 39 < w < 69 and l < 82
            if name == "marker":
                return 10 < w < 25 and 72 < l < 109
            if name.endswith("block"):
                return 30 < w < 68 and 35 < l < 77
            if name == "keyboard":
                return 85 < w < 160 and l > 300
            if name == "phone":
                return 54 < w < 83 and 115 < l < 170
            if name == "mouse":
                return 40 < w < 79 and 85 < l < 115 and l > 1.22 * w
            if name == "milk":
                return 55 < w < 91 and 60 < l < 97
            if name == "juice":
                return 46 < w < 105 and 60 < l < 122
            if name == "jello":
                return 50 < w < 88 and 70 < l < 118
            if name == "macaroni":
                return 20 < w < 57 and 102 < l < 163
            if name == "bowl":
                return 125 < w < 200 and l < 210
            if name == "cheez_it":
                return 40 < w < 112 and 130 < l < 222
            return True

        ids = [i for i, r in enumerate(rects) if match(r)]
        if len(ids) <= index:
            raise ValueError(f"no matching silhouette for {name} #{index + 1}")
        i = ids[index]
        (u, y), (w, d), angle = rects[i]
        heading = -np.deg2rad(angle + (90 if d > w else 0))
        if name in ("yellow_block", "red_block", "milk", "juice", "apple"):
            heading = 0.0
        if name == "juice":
            # The printed side can skew the minimum-area rectangle. Locate the
            # dark horizontal fold between the two slopes of the carton roof.
            x0, y0, width, length = cv2.boundingRect(contours[i])
            centre = y0 + length // 2
            band = v[centre - 9 : centre + 10, x0 + width // 3 : x0 + 5 * width // 6]
            y = centre - 9 + np.argmin(band.mean(axis=1))
            u = x0 + width / 2
        if name == "apple":
            # The top half is red and the lower half blends into wood.
            x0, y0 = int(u) - 25, int(y) - 25
            _, _, stem, _ = cv2.minMaxLoc(v[y0 : y0 + 51, x0 : x0 + 51])
            u, y = x0 + stem[0], y0 + stem[1]
        if name == "banana":
            m = cv2.moments(contours[i])
            u, y = m["m10"] / m["m00"], m["m01"] / m["m00"]
        if name == "bowl":
            (u, y), _ = cv2.minEnclosingCircle(contours[i])
            heading = 0.0
        return table_xy(u, y, height), float(heading)


def plan(task, rgb):
    table = Table(rgb)
    objects, destination = TASKS[task]
    if destination.endswith("bin"):
        dest, axis = table.bin_pose(destination)
    else:
        dest = table.destination(destination)
    jobs = []
    for i, name in enumerate(objects):
        index = objects[:i].count(name)
        if task == "bbq_sauce_in_bin" and dest[1] > 0:
            # Fill the near slot with the bottle on the same side as the bin.
            index = 1 - index
        xy, heading = table.locate(name, index)
        z = HEIGHTS[name][1]
        if name == "bowl":  # straddle the rim nearest the shoulder
            xy = (xy[0] - 0.071, xy[1])
        x, y = dest
        if destination.endswith("bin"):
            offset = i - (len(objects) - 1) / 2
            release = max(0.16, z + 0.065)
            if name == "mustard" and len(objects) == 1:
                # Avoid a bounce or tip when setting the tall bottle upright.
                release = z + 0.038
            elif task == "clutter_plastic":
                # Lower the tall jugs close to the floor, leaving room for the
                # last jug along the length of the rotated bin.
                x, y = map(float, dest + (offset * 0.093) * axis)
                release = max(0.129, z + 0.034)
            elif task == "condiments_in_bin":
                # Work around the bin, keeping each drop on the carrying
                # arm's side. Keep the first two bottles low so they stay
                # upright and leave the far half free for both sauces.
                along, across, gap = (
                    (-0.082, 0.043, 0.058),
                    (-0.055, -0.057, 0.044),
                    (0.089, -0.047, 0.051),
                    (0.059, 0.055, 0.085),
                )[i]
                delta = along * axis + across * np.array([-axis[1], axis[0]])
                x, y = map(float, dest + delta)
                release = z + gap
            else:
                x += offset * 0.068
            # The low food tin shares a crowded table with upright bottles.
            clearance = max(z + 0.205, 0.325 if name == "tuna" else 0.0)
        else:
            release = z + {
                "red_block": 0.063,
                "raisin": 0.072,
                "keyboard": 0.045,
                "mug": 0.134,
                "pail": 0.24,
                "bowl": 0.065,
                "wooden_bowl": 0.115,
            }.get(destination, 0.053)
            if destination == "bowl" and len(objects) == 2:
                # Separate the two drops across the banana's short axis so
                # the cube lands inside the bowl without riding up the fruit.
                angle = jobs[0].heading if i else heading
                offset = 0.031 if i else -0.031
                x += float(offset * np.cos(angle))
                y += float(offset * np.sin(angle))
                release = 0.105
            # Keep the palm and tilted wrist clear of high rims on the far
            # side of the table. Leave space for the first item in a sequence.
            if destination in ("bowl", "wooden_bowl", "pail", "mug"):
                clearance = release + 0.125
            else:
                clearance = max(0.14, release + 0.055)
        jobs.append(Transfer(name, (*xy, z), (x, y, release), heading, clearance))
    return jobs
