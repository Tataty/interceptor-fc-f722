#!/usr/bin/env python3
"""Скан плаcкої деталі (пластина рами) -> DXF + макрос FreeCAD (Sketch + Extrude).

Приклад:
    python scan2cad.py scan.png --dpi 300 --thickness 2
"""
import argparse
import math
from pathlib import Path

import cv2
import ezdxf
import numpy as np
from skimage.segmentation import watershed

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("--dpi", type=float, default=300, help="DPI скану (A4 2480x3508 = 300)")
ap.add_argument("--thickness", type=float, default=2.0, help="товщина пластини, мм")
ap.add_argument("--eps", type=float, default=0.5, help="допуск спрощення контуру, мм")
ap.add_argument("--snap", type=float, default=15, help="прив'язка кутів ребер до кратних N градусів (0 = вимк.)")
ap.add_argument("--snap-tol", type=float, default=4, help="допуск прив'язки кута, градуси")
ap.add_argument("--max-hole", type=float, default=6.0, help="круглі отвори діаметром до N мм стають колами")
ap.add_argument("--bg", type=float, default=95, help="яскравість (після сильного розмиття), вище якої точно фон")
ap.add_argument("--shadow", type=float, default=20, help="яскравість, нижче якої тінь (теж фон)")
ap.add_argument("--plate", type=float, default=75, help="яскравість, нижче якої точно деталь")
ap.add_argument("--asym", action="store_true", help="деталь несиметрична: не фільтрувати отвори за дзеркальною парою")
ap.add_argument("--name", default=None, help="ім'я деталі / вихідних файлів")
a = ap.parse_args()

src = Path(a.image)
name = a.name or src.stem
MM = 25.4 / a.dpi  # мм на піксель

# --- 1. маска деталі: watershed по градієнту ------------------------------
# Плавні переходи (ореол навколо деталі, тінь у вирізах) мають малий градієнт,
# справжній край — різкий, тому межа сегментації сідає саме на край.
gray = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
H, W = gray.shape
blur = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.5)
grad = cv2.magnitude(cv2.Sobel(blur, cv2.CV_32F, 1, 0), cv2.Sobel(blur, cv2.CV_32F, 0, 1))

k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
# на сильному розмитті текстура карбону усереднюється до ~60, а фон лишається світлим
blur_big = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 6)
bg_seed = ((blur_big > a.bg) | (blur < a.shadow)).astype(np.uint8)
bg_seed = cv2.morphologyEx(bg_seed, cv2.MORPH_OPEN, k5)
bg_seed[[0, -1], :] = 1
bg_seed[:, [0, -1]] = 1
# зерна деталі — темні пікселі далеко від фону (щоб не зачепити тінь-градієнт)
dist_bg = cv2.distanceTransform(1 - bg_seed, cv2.DIST_L2, 5)
plate_seed = (blur < a.plate) & (dist_bg > 3.0 / MM)
markers = np.zeros((H, W), np.int32)
markers[bg_seed > 0] = 1
markers[plate_seed] = 2
labels = watershed(grad, markers)
mask = (labels == 2).astype(np.uint8) * 255
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k5)

contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
hier = hier[0]


def touches_border(c):
    x, y, w, h = cv2.boundingRect(c)
    return x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1


outer_candidates = [i for i, c in enumerate(contours) if hier[i][3] == -1 and not touches_border(c)]
oi = max(outer_candidates, key=lambda i: cv2.contourArea(contours[i]))
outer = contours[oi]
min_hole_px = 1.0 / MM**2  # отвори менші за 1 мм² — шум
holes = [contours[i] for i in range(len(contours))
         if hier[i][3] == oi and cv2.contourArea(contours[i]) > min_hole_px]

# --- 2. малі круглі отвори: Hough (всередині вони сірі, як карбон) --------
filled = np.zeros((H, W), np.uint8)
cv2.drawContours(filled, [outer], -1, 255, -1)
for h in holes:
    cv2.drawContours(filled, [h], -1, 0, -1)
bx, by, bw, bh = cv2.boundingRect(outer)
roi = cv2.GaussianBlur(gray[by:by + bh, bx:bx + bw], (0, 0), 1.2)
found = cv2.HoughCircles(roi, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=2.0 / MM,
                         param1=150, param2=0.85,
                         minRadius=int(0.8 / MM), maxRadius=int(a.max_hole / 2 / MM))
hough = []
# від меншого радіуса до більшого: концентричне більше коло — це фаска, відкидаємо
for x, y, r in sorted([] if found is None else found[0], key=lambda c: c[2]):
    x, y, r = float(x + bx), float(y + by), float(r)
    # центр і все коло мають лежати на матеріалі деталі
    if cv2.pointPolygonTest(outer, (x, y), True) <= r or not filled[int(y), int(x)]:
        continue
    if any(math.hypot(x - hx, y - hy) < 1.5 / MM for hx, hy, _ in hough):
        continue
    hough.append((x, y, r))

# --- 3. вирівнювання: довга вісь пластини вертикально ---------------------
box = cv2.boxPoints(cv2.minAreaRect(outer))
edges = [box[(i + 1) % 4] - box[i] for i in range(4)]
long_edge = max(edges, key=np.linalg.norm)
theta = math.degrees(math.atan2(long_edge[1], long_edge[0]))
cx, cy = box.mean(axis=0)
small = (theta - 90 + 90) % 180 - 90  # у [-90, 90)


def rot_matrix(deg):
    return cv2.getRotationMatrix2D((float(cx), float(cy)), deg, 1.0)


def width_after(deg):
    return cv2.boundingRect(cv2.transform(outer.astype(np.float32), rot_matrix(deg)))[2]


rot = min((small, -small), key=width_after)
M = rot_matrix(rot)


def transform(pts):
    return cv2.transform(np.asarray(pts, np.float32).reshape(-1, 1, 2), M)[:, 0, :]


outer_r = transform(outer)
holes_r = [transform(h) for h in holes]


# --- 4. контур -> многокутник з прямими ребрами ---------------------------
def fit_polygon(pts):
    """approxPolyDP + уточнення кожного ребра fitLine по всіх точках контуру + прив'язка кутів."""
    approx = cv2.approxPolyDP(pts.reshape(-1, 1, 2), a.eps / MM, True)[:, 0, :]
    # індекси вершин у вихідному контурі
    idx = sorted({int(np.argmin(np.sum((pts - v) ** 2, axis=1))) for v in approx})
    n = len(idx)
    lines = []
    for i in range(n):
        i0, i1 = idx[i], idx[(i + 1) % n]
        seg = pts[i0:i1 + 1] if i1 > i0 else np.vstack([pts[i0:], pts[:i1 + 1]])
        # відкидаємо кінці ребра (закруглення фрези в кутах)
        trim = len(seg) // 6
        core = seg[trim:len(seg) - trim] if len(seg) - 2 * trim >= 2 else seg
        vx, vy, x0, y0 = cv2.fitLine(core.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        ang = math.degrees(math.atan2(vy, vx))
        if a.snap:
            snapped = round(ang / a.snap) * a.snap
            if abs(ang - snapped) <= a.snap_tol:
                ang = snapped
        d = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
        lines.append((np.array([x0, y0]), d, pts[i0]))
    verts = []
    for i in range(n):
        (p1, d1, _), (p2, d2, v2) = lines[i - 1], lines[i]
        cross = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(cross) < 1e-3:  # паралельні сусідні ребра — проєкція вихідної вершини
            verts.append(p2 + d2 * np.dot(v2 - p2, d2))
        else:
            t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / cross
            verts.append(p1 + d1 * t)
    return np.array(verts)


def densify(poly):
    """Точки через ~1 px уздовж ребер многокутника (для fitLine)."""
    out = []
    for p, q in zip(poly, np.roll(poly, -1, axis=0)):
        n = max(int(np.linalg.norm(q - p)), 1)
        out.extend(p + (q - p) * t for t in np.arange(n) / n)
    return np.array(out, np.float32)


outer_poly = fit_polygon(outer_r)
circles, hole_polys = [], []
for h in holes_r:
    area = cv2.contourArea(h)
    perim = cv2.arcLength(h.reshape(-1, 1, 2), True)
    d_mm = 2 * math.sqrt(area / math.pi) * MM
    if 4 * math.pi * area / perim**2 > 0.8 and d_mm <= a.max_hole:
        m = cv2.moments(h)
        circles.append((m["m10"] / m["m00"], m["m01"] / m["m00"], round(d_mm, 1)))
        continue
    # тінь від товщини пластини лише "з'їдає" виріз, тому опуклий виріз = його опукла оболонка
    hull = cv2.convexHull(h.reshape(-1, 1, 2))[:, 0, :]
    if area / cv2.contourArea(hull) > 0.9:
        h = densify(hull)
    hole_polys.append(fit_polygon(h))
# Hough ловить і текстуру карбону; рама симетрична, тож лишаємо отвори з дзеркальною парою
axis = (outer_poly[:, 0].min() + outer_poly[:, 0].max()) / 2
hough_r = [(float(p[0]), float(p[1]), r) for p, (_, _, r) in zip(transform([h[:2] for h in hough]), hough)] if hough else []
for x, y, r in hough_r:
    if a.asym or any(abs(2 * axis - x2 - x) < 1 / MM and abs(y2 - y) < 1 / MM for x2, y2, _ in hough_r):
        circles.append((x, y, round(2 * r * MM, 1)))

# --- 5. пікселі -> мм, початок координат у центрі, Y вгору ----------------
x0, y0 = outer_poly.min(axis=0)
x1, y1 = outer_poly.max(axis=0)
ox, oy = (x0 + x1) / 2, (y0 + y1) / 2


def to_mm(p):
    return ((p[0] - ox) * MM, -(p[1] - oy) * MM)


outer_mm = [to_mm(p) for p in outer_poly]
holes_mm = [[to_mm(p) for p in hp] for hp in hole_polys]
circles_mm = [(*to_mm((x, y)), d) for x, y, d in circles]

# --- 6. вихідні файли -----------------------------------------------------
out_dir = src.parent

# debug-накладка: червоне — контур, зелене — вершини, синє — отвори
vis = cv2.cvtColor(cv2.warpAffine(gray, M, (W, H), borderValue=255), cv2.COLOR_GRAY2BGR)
for poly in [outer_poly] + hole_polys:
    cv2.polylines(vis, [np.round(poly).astype(np.int32)], True, (0, 0, 255), 2)
    for v in poly:
        cv2.circle(vis, tuple(np.round(v).astype(int)), 5, (0, 200, 0), -1)
for x, y, d in circles:
    cv2.circle(vis, (round(x), round(y)), round(d / 2 / MM), (255, 0, 0), 2)
pad = 60
crop = vis[max(0, int(y0) - pad):int(y1) + pad, max(0, int(x0) - pad):int(x1) + pad]
cv2.imwrite(str(out_dir / f"{name}_check.png"), crop)

# DXF
doc = ezdxf.new("R2010")
doc.header["$INSUNITS"] = 4  # мм
msp = doc.modelspace()
for poly in [outer_mm] + holes_mm:
    msp.add_lwpolyline(poly, close=True)
for x, y, d in circles_mm:
    msp.add_circle((x, y), d / 2)
doc.saveas(out_dir / f"{name}.dxf")


# FreeCAD macro
def fmt(pts):
    return "[" + ", ".join(f"({x:.3f}, {y:.3f})" for x, y in pts) + "]"


macro = f'''# Згенеровано scan2cad.py з {src.name}. Macro -> Macros... -> Execute
import FreeCAD as App
import Part
import Sketcher

THICKNESS = {a.thickness}  # мм, зміни під свою пластину

OUTER = {fmt(outer_mm)}
HOLES = [
{chr(10).join("    " + fmt(h) + "," for h in holes_mm)}
]
CIRCLES = [  # (x, y, діаметр)
{chr(10).join(f"    ({x:.3f}, {y:.3f}, {d})," for x, y, d in circles_mm)}
]

doc = App.ActiveDocument or App.newDocument("{name}")
sk = doc.addObject("Sketcher::SketchObject", "{name}_sketch")


def add_loop(pts):
    first = sk.GeometryCount
    n = len(pts)
    for i in range(n):
        (xa, ya), (xb, yb) = pts[i], pts[(i + 1) % n]
        sk.addGeometry(Part.LineSegment(App.Vector(xa, ya, 0), App.Vector(xb, yb, 0)))
    sk.addConstraint([Sketcher.Constraint("Coincident", first + i, 2, first + (i + 1) % n, 1) for i in range(n)])


add_loop(OUTER)
for h in HOLES:
    add_loop(h)
for x, y, d in CIRCLES:
    g = sk.addGeometry(Part.Circle(App.Vector(x, y, 0), App.Vector(0, 0, 1), d / 2))
    sk.addConstraint(Sketcher.Constraint("Diameter", g, d))

ext = doc.addObject("Part::Extrusion", "{name}")
ext.Base = sk
ext.DirMode = "Custom"
ext.Dir = App.Vector(0, 0, 1)
ext.LengthFwd = THICKNESS
ext.Solid = True
ext.FaceMakerClass = "Part::FaceMakerBullseye"
sk.Visibility = False
doc.recompute()
if App.GuiUp:
    import FreeCADGui
    FreeCADGui.SendMsgToActiveView("ViewFit")
'''
(out_dir / f"{name}.FCMacro").write_text(macro)

# --- 7. звіт ---------------------------------------------------------------
print(f"Поворот скану: {rot:.2f}°")
print(f"Габарит пластини: {(x1 - x0) * MM:.1f} x {(y1 - y0) * MM:.1f} мм, вершин контуру: {len(outer_mm)}")
print(f"Вирізи-многокутники: {len(holes_mm)} ({', '.join(str(len(h)) + ' верш.' for h in holes_mm)})")
print("Круглі отвори (x, y, Ø мм):")
for x, y, d in sorted(circles_mm, key=lambda c: (-c[1], c[0])):
    print(f"  ({x:7.2f}, {y:7.2f})  Ø{d}")
print(f"Файли: {name}.dxf, {name}.FCMacro, {name}_check.png")
