"""Render an original synthetic parcel depot. No external assets or person imagery."""

import math
import random
from collections.abc import Iterator

import numpy as np
from PIL import Image, ImageColor, ImageDraw

W, H, FPS = 768, 432, 30
SCALE = 3
type Point = tuple[float, float]
type Colour = tuple[int, int, int]


def tint(colour: str | Colour, power: float) -> Colour:
    r, g, b = ImageColor.getrgb(colour)[:3] if isinstance(colour, str) else colour
    return min(255, round(r * power)), min(255, round(g * power)), min(255, round(b * power))


class Depot:
    """Orthographic projection with separate light, edge and contact shading."""

    def __init__(self, camera: int, image: Image.Image, origin: Point):
        self.camera = camera
        self.image = image
        self.origin = origin
        self.pen = ImageDraw.Draw(image, "RGBA")
        angle = math.radians([23, -30, 13, -16][camera - 1])
        self.c, self.s = math.cos(angle), math.sin(angle)
        self.pitch = [0.57, 0.68, 0.61, 0.53][camera - 1]
        self.unit = [68, 62, 71, 68][camera - 1] * SCALE

    def p(self, x: float, y: float, z: float = 0) -> Point:
        return (
            self.origin[0] + self.unit * (self.c * x - self.s * y),
            self.origin[1] + self.unit * ((self.s * x + self.c * y) * self.pitch - z * 0.84),
        )

    def panel(self, x, y, w, d, z, colour):
        self.pen.polygon(
            [self.p(x, y, z), self.p(x + w, y, z), self.p(x + w, y + d, z), self.p(x, y + d, z)],
            fill=colour,
        )

    def shadow(self, x, y, w, d, h):
        for i in range(1, 7):
            a = i * 0.035
            self.panel(
                x - a / 2 + h * 0.25, y - a / 2 + h * 0.35, w + a, d + a, 0, (18, 34, 49, 13)
            )
        self.panel(x - 0.04, y, w + 0.08, d + 0.06, 0, (8, 31, 48, 60))

    def box(self, x, y, z, w, d, h, colour):
        x1, y1, top = x + w, y + d, z + h
        # The visible end changes with camera azimuth.
        end = x1 if self.s > 0 else x
        self.pen.polygon(
            [self.p(end, y, z), self.p(end, y1, z), self.p(end, y1, top), self.p(end, y, top)],
            tint(colour, 0.60),
        )
        self.pen.polygon(
            [self.p(x, y1, z), self.p(x1, y1, z), self.p(x1, y1, top), self.p(x, y1, top)],
            tint(colour, 0.79),
        )
        self.panel(x, y, w, d, top, colour)
        if h > 0.16:
            self.pen.line([self.p(x, y1, top), self.p(x1, y1, top)], (255, 255, 249, 118), 2)

    def parcel(self, x, y, z, w, d, h, colour):
        self.box(x, y, z, w, d, h, colour)
        a = x + w * 0.42
        self.panel(a, y, 0.095, d, z + h, tint(colour, 1.14))
        self.box(a, y + d, z + h * 0.42, 0.095, 0.005, h * 0.58, tint(colour, 1.10))
        self.panel(x + 0.07, y + d * 0.35, w * 0.22, d * 0.44, z + h, "#f6f4ee")
        for i in range(5):
            self.panel(x + 0.09 + i * 0.017, y + d * 0.45, 0.008, d * 0.13, z + h, "#343f46")

    def floor(self):
        for x in range(-10, 10, 2):
            for y in range(-12, 12, 2):
                self.panel(x, y, 1.991, 1.991, 0, (255, 255, 248, 24 + (x * 13 + y * 7) % 19))
                for a in (x + 0.06, x + 1.94):
                    self.panel(a, y + 0.06, 0.023, 0.023, 0, "#687c85")
        # Brushed path and painted safety lines.
        self.panel(-10, -1.37, 20, 2.74, 0, (59, 80, 91, 70))
        for side in [-1, 1]:
            self.panel(-10, 1.36 * side, 20, 0.065, 0, "#f5f1da")
            self.panel(-10, 1.53 * side, 20, 0.045, 0, "#d6bb76")
            for x in range(-10, 10):
                self.panel(x + 0.1, 1.01 * side, 0.33, 0.023, 0, (246, 250, 248, 179))
        direction = 1 if self.camera in (1, 2) else -1
        for i in (-5.6, -2.8, 0, 2.8, 5.6):
            for step in (0, 0.28):
                self.pen.line(
                    [
                        self.p(i + step, -0.31),
                        self.p(i + step + direction * 0.28, 0),
                        self.p(i + step, 0.31),
                    ],
                    (240, 245, 229, 182),
                    4 * SCALE,
                )
        for offset in (-4.8, 3.05):
            for i in range(6):
                a = offset + i * 0.31
                self.pen.polygon(
                    [
                        self.p(a, -1.62),
                        self.p(a + 0.14, -1.62),
                        self.p(a + 0.39, -1.95),
                        self.p(a + 0.25, -1.95),
                    ],
                    "#ffe29e",
                )

    def rack(self, x, y, rng):
        self.shadow(x, y, 2.91, 1.04, 1.82)
        for a in (x, x + 2.83):
            self.box(a, y, 0, 0.08, 0.08, 2.06, "#5a788c")
        for z in (0.07, 1.03):
            self.box(x, y, z, 2.91, 1.03, 0.09, "#637684")
            for j in range(4):
                if rng.random() > 0.16:
                    self.parcel(
                        x + 0.13 + j * 0.68,
                        y + 0.11,
                        z + 0.09,
                        0.60,
                        0.78,
                        rng.uniform(0.45, 0.80),
                        rng.choice(["#d7af86", "#c39677", "#e0be99", "#dcd9cb", "#a7b9c3"]),
                    )
            self.box(x, y + 1.03, z + 0.02, 2.91, 0.03, 0.12, "#e3ab76")
            for j in range(4):
                self.box(x + 0.22 + j * 0.68, y + 1.065, z + 0.045, 0.24, 0.01, 0.07, "#e7eef1")
        for a in (x, x + 2.83):
            self.box(a, y + 1.02, 0, 0.08, 0.09, 2.06, "#4a7489")
            self.box(a - 0.025, y + 1, 0, 0.13, 0.15, 0.32, "#e8c48d")

    def rollers(self, y, rng):
        self.shadow(-10, y, 20, 1.1, 0.58)
        for i in range(-9, 9, 2):
            self.box(i, y + 0.94, 0, 0.11, 0.13, 0.57, "#5b7584")
        self.box(-10, y, 0.45, 20, 1.08, 0.13, "#536b79")
        for i in range(-70, 70):
            self.box(i * 0.145, y + 0.08, 0.58, 0.105, 0.92, 0.035, "#adb8c2")
            self.panel(i * 0.145 + 0.012, y + 0.08, 0.024, 0.92, 0.616, "#e6e8ed")
        for side in (y, y + 1):
            self.box(-10, side, 0.56, 20, 0.08, 0.11, "#7699a1")
        for i in range(-9, 8, 2):
            if rng.random() > 0.25:
                self.parcel(i, y + 0.15, 0.62, 0.91, 0.78, 0.55, "#c9a87f")

    def pallets(self, y, rng):
        for i in range(-8, 8, 2):
            x = i + 0.1
            self.panel(i, y - 0.1, 1.71, 1.61, 0, "#d6dad2")
            self.panel(i + 0.04, y - 0.06, 1.63, 1.53, 0, "#9ba4a3")
            if rng.random() < 0.2:
                continue
            self.shadow(x, y, 1.5, 1.4, 0.54)
            self.box(x, y, 0, 1.5, 1.4, 0.1, "#997754")
            for j in range(7):
                self.box(x + 0.21 * j, y, 0.1, 0.18, 1.4, 0.07, "#d9b58c")
            if rng.random() > 0.15:
                for j in range(2):
                    for k in range(2):
                        self.parcel(
                            x + 0.06 + k * 0.7,
                            y + 0.05 + j * 0.66,
                            0.17,
                            0.66,
                            0.62,
                            0.62,
                            rng.choice(["#dda778", "#c7af97", "#e1b890"]),
                        )

    def background(self):
        rng = random.Random(992 + self.camera)
        self.floor()
        if self.camera in (2, 4):
            self.rollers(-5.4, rng)
            self.pallets(-3.55, rng)
        else:
            for x in range(-10, 9, 3):
                self.rack(x, -4.75, rng)
            self.rollers(-3.12, rng)
        # Tubular guardrail and alternating posts.
        for i in range(-8, 9, 2):
            if (i // 2 + self.camera) % 3 == 0:
                continue
            self.shadow(i, 2.05, 1.78, 0.12, 0.57)
            for dx in (0, 1.68):
                self.box(i + dx, 2.03, 0, 0.1, 0.10, 0.57, "#e5b66d")
                self.box(i + dx - 0.03, 2, 0, 0.16, 0.16, 0.15, "#425361")
            self.box(i, 2.04, 0.53, 1.78, 0.09, 0.07, "#f2c37f")

        if self.camera in (1, 4):
            self.pallets(2.46, rng)
            self.rollers(4.7, rng)
        else:
            self.rollers(2.92, rng)
            for x in range(-10, 9, 3):
                self.rack(x, 5.4, rng)

    def cart(self, colour: str):
        self.shadow(-0.84, -0.6, 1.68, 1.2, 0.52)
        for x in (-0.66, 0.4):
            self.box(x, -0.54, 0.01, 0.27, 1.08, 0.24, "#273642")
        self.box(-0.84, -0.61, 0.13, 1.68, 1.22, 0.15, "#293948")
        self.box(-0.85, -0.62, 0.26, 1.70, 1.24, 0.43, colour)
        for x in (-0.77, 0.55):
            self.box(x, 0.622, 0.40, 0.22, 0.01, 0.08, "#fffbe5")
        for j in range(5):
            self.box(-0.18 + 0.085 * j, 0.623, 0.38, 0.04, 0.01, 0.15, "#3c4657")
        self.box(-0.71, -0.51, 0.69, 1.42, 1.02, 0.07, "#344554")
        self.box(-0.63, -0.42, 0.76, 1.26, 0.84, 0.14, "#ecefe9")
        self.box(-0.58, -0.37, 0.9, 1.16, 0.74, 0.17, colour)
        self.panel(-0.16, -0.37, 0.28, 0.74, 1.07, "#f5f3ec")
        self.panel(-0.51, -0.24, 0.2, 0.33, 1.08, "#fdfbf2")
        for j in range(5):
            self.panel(-0.49 + j * 0.035, -0.19, 0.02, 0.17, 1.09, "#354552")


def background(camera: int) -> Image.Image:
    image = Image.new("RGB", (W * SCALE, H * SCALE), "#8f9ba1")
    stage = Depot(camera, image, (W * SCALE / 2, H * SCALE * 0.56))
    stage.background()
    image = image.resize((W, H), Image.Resampling.LANCZOS)
    y, x = np.mgrid[0:H, 0:W]
    light = (
        1.02
        - 0.2 * ((x / W - 0.4) ** 2 + (y / H - 0.42) ** 2)
        + 0.08 * np.cos((x + y * 0.42) / 104 + camera)
    )
    noise = np.random.default_rng(camera).normal(0, 1.9, size=(H, W))
    pixels = np.asarray(image) * light[..., None] + noise[..., None]
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def sprite(camera: int, colour: str) -> Image.Image:
    image = Image.new("RGBA", (200 * SCALE, 190 * SCALE))
    stage = Depot(camera, image, (100 * SCALE, 120 * SCALE))
    stage.cart(colour)
    return image.resize((200, 190), Image.Resampling.LANCZOS)


# Animation times drive the renderer alone. The measurement pass only sees decoded RGB.
ROUTES = {
    1: [(-1, 6.2, "#ff5422"), (7.3, 14, "#2562fa"), (16, 25, "#ffbe20")],
    2: [(-2.2, 6.5, "#16dcc9"), (7.4, 13.6, "#ff5422"), (15, 22, "#277cfa")],
    3: [(0, 6.8, "#ffba19"), (7.2, 13.3, "#f42c6f"), (14.7, 20.1, "#ff5422"), (21, 27, "#0ed6ae")],
    4: [
        (-1.5, 6.2, "#3464fe"),
        (6.8, 13.9, "#ffaf18"),
        (15.4, 19.4, "#cb29ea"),
        (19.8, 26, "#ff5422"),
    ],
}


def frames(camera: int, start: int, end: int) -> Iterator[Image.Image]:
    floor = background(camera)
    sprites = {colour: sprite(camera, colour) for _, _, colour in ROUTES[camera]}
    projection = Depot(camera, floor, (W * SCALE / 2, H * SCALE * 0.56))
    for i in range(start * FPS, end * FPS):
        second = i / FPS
        image = floor.copy()
        for a, b, colour in ROUTES[camera]:
            if a <= second < b:
                u = ((second - a) / (b - a) - 0.5) * 14.8
                x, y = projection.p(u if camera in (1, 2) else -u, 0)
                item = sprites[colour]
                image.paste(item, (round(x / SCALE) - 100, round(y / SCALE) - 120), item)
        yield image
