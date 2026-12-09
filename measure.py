#!/usr/bin/env python3
"""Лінійка для сканів: малюєш лінії мишкою — бачиш їхні довжини в мм.

    python3 measure.py scan.png [--dpi 300]
"""
import argparse
import math
import tkinter as tk
from tkinter import simpledialog

from PIL import Image, ImageTk

HELP = """ЛКМ — клік: початок, клік: кінець
Shift — прив'язка 0/45/90°
Колесо — зум під курсором
ПКМ/СКМ + тягни — рух
Esc — скасувати лінію
Ctrl+Z / BackSpace — видалити останню
Delete — видалити виділену
C — калібрування по лінії
F — вписати у вікно"""


class Measure:
    def __init__(self, root, path, dpi):
        self.root = root
        self.img = Image.open(path).convert("RGB")
        self.mm_per_px = 25.4 / dpi
        self.lines = []  # (x1, y1, x2, y2) у пікселях зображення
        self.start = None  # початок поточної лінії
        self.scale, self.ox, self.oy = 1.0, 0.0, 0.0  # зум і зображення-координата лівого верхнього кута
        self.pan = None
        self.fitted = False

        root.title(f"measure — {path}")
        root.geometry("1400x900")
        self.status = tk.Label(root, anchor="w", font=("monospace", 10))
        self.status.pack(side="bottom", fill="x")
        side = tk.Frame(root)
        side.pack(side="right", fill="y")
        self.listbox = tk.Listbox(side, width=30, font=("monospace", 10), exportselection=False)
        self.listbox.pack(fill="both", expand=True)
        tk.Label(side, text=HELP, justify="left", anchor="w", font=("monospace", 9)).pack(fill="x")
        self.canvas = tk.Canvas(root, bg="#202020", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(side="left", fill="both", expand=True)

        c = self.canvas
        c.bind("<Configure>", self.on_resize)
        c.bind("<Button-1>", self.on_click)
        c.bind("<Motion>", self.on_motion)
        for b in (2, 3):
            c.bind(f"<Button-{b}>", self.on_pan_start)
            c.bind(f"<B{b}-Motion>", self.on_pan)
        c.bind("<Button-4>", lambda e: self.zoom(e, 1.25))  # Linux
        c.bind("<Button-5>", lambda e: self.zoom(e, 0.8))
        c.bind("<MouseWheel>", lambda e: self.zoom(e, 1.25 if e.delta > 0 else 0.8))  # Windows/macOS
        root.bind("<Escape>", self.cancel)
        root.bind("<Control-z>", self.undo)
        root.bind("<BackSpace>", self.undo)
        root.bind("<Delete>", self.delete_selected)
        root.bind("<Key-c>", self.calibrate)
        root.bind("<Key-C>", self.calibrate)
        root.bind("<Key-f>", lambda e: self.fit())
        root.bind("<Key-F>", lambda e: self.fit())
        self.listbox.bind("<<ListboxSelect>>", lambda e: self.render())

    # --- координати ---
    def to_canvas(self, x, y):
        return (x - self.ox) * self.scale, (y - self.oy) * self.scale

    def to_img(self, cx, cy):
        return cx / self.scale + self.ox, cy / self.scale + self.oy

    def length_mm(self, ln):
        return math.hypot(ln[2] - ln[0], ln[3] - ln[1]) * self.mm_per_px

    @staticmethod
    def angle(ln):
        return math.degrees(math.atan2(-(ln[3] - ln[1]), ln[2] - ln[0])) % 180

    def snap(self, x, y, shift):
        if not (shift and self.start):
            return x, y
        sx, sy = self.start
        a = round(math.atan2(y - sy, x - sx) / (math.pi / 4)) * (math.pi / 4)
        d = (x - sx) * math.cos(a) + (y - sy) * math.sin(a)
        return sx + d * math.cos(a), sy + d * math.sin(a)

    # --- малювання ---
    def fit(self):
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        W, H = self.img.size
        self.scale = min(cw / W, ch / H)
        self.ox = -(cw / self.scale - W) / 2
        self.oy = -(ch / self.scale - H) / 2
        self.render()

    def render(self):
        c = self.canvas
        c.delete("all")
        cw, ch = c.winfo_width(), c.winfo_height()
        W, H = self.img.size
        x0, y0 = max(0, int(self.ox)), max(0, int(self.oy))
        x1 = min(W, int(self.ox + cw / self.scale) + 2)
        y1 = min(H, int(self.oy + ch / self.scale) + 2)
        if x1 > x0 and y1 > y0:
            size = (max(1, round((x1 - x0) * self.scale)), max(1, round((y1 - y0) * self.scale)))
            resample = Image.Resampling.NEAREST if self.scale >= 2 else Image.Resampling.BILINEAR
            self.tkimg = ImageTk.PhotoImage(self.img.crop((x0, y0, x1, y1)).resize(size, resample))
            c.create_image(*self.to_canvas(x0, y0), image=self.tkimg, anchor="nw")
        sel = self.listbox.curselection()
        for i, ln in enumerate(self.lines):
            color = "#00e5ff" if sel and sel[0] == i else "#ffd400"
            self.draw_line(ln, color, f"{i + 1}: {self.length_mm(ln):.2f} мм")

    def draw_line(self, ln, color, text, tag="line"):
        c = self.canvas
        ax, ay = self.to_canvas(ln[0], ln[1])
        bx, by = self.to_canvas(ln[2], ln[3])
        c.create_line(ax, ay, bx, by, fill=color, width=2, tags=tag)
        for px, py in ((ax, ay), (bx, by)):
            c.create_oval(px - 3, py - 3, px + 3, py + 3, outline=color, width=2, tags=tag)
        t = c.create_text((ax + bx) / 2 + 8, (ay + by) / 2 - 8, text=text, fill=color,
                          anchor="sw", font=("monospace", 11, "bold"), tags=tag)
        r = c.create_rectangle(c.bbox(t), fill="#000000", outline="", tags=tag)
        c.tag_raise(t, r)

    def update_list(self):
        sel = self.listbox.curselection()
        self.listbox.delete(0, "end")
        for i, ln in enumerate(self.lines):
            self.listbox.insert("end", f"{i + 1:>2}. {self.length_mm(ln):8.2f} мм {self.angle(ln):6.1f}°")
        if sel and sel[0] < len(self.lines):
            self.listbox.selection_set(sel[0])

    # --- події ---
    def on_resize(self, e):
        if not self.fitted:
            self.fitted = True
            self.fit()
        else:
            self.render()

    def on_click(self, e):
        x, y = self.snap(*self.to_img(e.x, e.y), e.state & 0x1)
        if self.start is None:
            self.start = (x, y)
            return
        ln = (*self.start, x, y)
        self.start = None
        if math.hypot(ln[2] - ln[0], ln[3] - ln[1]) < 0.5:
            return
        self.lines.append(ln)
        print(f"#{len(self.lines)}: {self.length_mm(ln):.2f} мм, {self.angle(ln):.1f}°")
        self.update_list()
        self.render()

    def on_motion(self, e):
        x, y = self.snap(*self.to_img(e.x, e.y), e.state & 0x1)
        text = (f"x={x * self.mm_per_px:7.2f}  y={y * self.mm_per_px:7.2f} мм   "
                f"зум {self.scale:.2f}x   {25.4 / self.mm_per_px:.1f} DPI")
        self.canvas.delete("live")
        if self.start:
            ln = (*self.start, x, y)
            self.draw_line(ln, "#ff4040", f"{self.length_mm(ln):.2f} мм", tag="live")
            text += f"   |   довжина {self.length_mm(ln):.2f} мм, кут {self.angle(ln):.1f}°"
        self.status.config(text=text)

    def on_pan_start(self, e):
        self.pan = (e.x, e.y, self.ox, self.oy)

    def on_pan(self, e):
        x, y, ox, oy = self.pan
        self.ox = ox - (e.x - x) / self.scale
        self.oy = oy - (e.y - y) / self.scale
        self.render()

    def zoom(self, e, factor):
        ix, iy = self.to_img(e.x, e.y)
        self.scale = min(max(self.scale * factor, 0.05), 40)
        self.ox, self.oy = ix - e.x / self.scale, iy - e.y / self.scale
        self.render()
        self.on_motion(e)

    def cancel(self, e=None):
        self.start = None
        self.canvas.delete("live")

    def undo(self, e=None):
        if self.start:
            self.cancel()
        elif self.lines:
            self.lines.pop()
            self.update_list()
            self.render()

    def delete_selected(self, e=None):
        sel = self.listbox.curselection()
        if sel:
            del self.lines[sel[0]]
            self.listbox.selection_clear(0, "end")
            self.update_list()
            self.render()

    def calibrate(self, e=None):
        """Задати реальну довжину виділеної (або останньої) лінії — перерахує масштаб усіх."""
        if not self.lines:
            return
        sel = self.listbox.curselection()
        i = sel[0] if sel else len(self.lines) - 1
        ln = self.lines[i]
        val = simpledialog.askfloat("Калібрування", f"Реальна довжина лінії #{i + 1}, мм:",
                                    parent=self.root, minvalue=0.001)
        if val:
            self.mm_per_px = val / math.hypot(ln[2] - ln[0], ln[3] - ln[1])
            print(f"Масштаб: {25.4 / self.mm_per_px:.2f} DPI")
            self.update_list()
            self.render()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--dpi", type=float, default=300)
    args = ap.parse_args()
    root = tk.Tk()
    Measure(root, args.image, args.dpi)
    root.mainloop()
