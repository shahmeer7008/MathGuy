# Handwritten Math Equation Solver (Full Working Version)

import cv2
import numpy as np
import easyocr
import sympy as sp
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

# ----------------------------
# Math Solver Application
# ----------------------------
class HandwrittenMathSolver:
    def __init__(self):
        self.camera = cv2.VideoCapture("http://10.49.178.183:8080/video")

        self.reader = easyocr.Reader(['en'], gpu=False)
        self.setup_gui()
        self.update_video_feed()

    # ----------------------------
    # GUI SETUP
    # ----------------------------
    def setup_gui(self):
        self.root = tk.Tk()
        self.root.title("Handwritten Math Solver")
        self.root.geometry("900x650")

        self.video_label = tk.Label(self.root)
        self.video_label.pack(pady=10)

        btn_frame = ttk.Frame(self.root)
        btn_frame.pack(pady=10)

        ttk.Button(
            btn_frame, text="Capture & Solve",
            command=self.capture_and_solve
        ).pack(side=tk.LEFT, padx=5)

        self.eq_label = tk.Label(
            self.root, text="Detected Equation:",
            font=("Arial", 14)
        )
        self.eq_label.pack(anchor="w", padx=20)

        self.sol_label = tk.Label(
            self.root, text="Solution:",
            font=("Arial", 16, "bold")
        )
        self.sol_label.pack(anchor="w", padx=20)

    # ----------------------------
    # VIDEO FEED
    # ----------------------------
    def update_video_feed(self):
        ret, frame = self.camera.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (720, 480))
            img = ImageTk.PhotoImage(Image.fromarray(frame))
            self.video_label.configure(image=img)
            self.video_label.image = img
        self.root.after(10, self.update_video_feed)

    # ----------------------------
    # IMAGE CAPTURE + OCR
    # ----------------------------
    def capture_and_solve(self):
        ret, frame = self.camera.read()
        if not ret:
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        text = self.ocr_image(gray)


        self.eq_label.config(text=f"Detected Equation: {text}")

        solution = self.solve_expression(text)
        self.sol_label.config(text=f"Solution: {solution}")

    # ----------------------------
    # IMAGE PREPROCESSING
    # ----------------------------
    def preprocess(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(
            blur, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        return thresh

    # ----------------------------
    # OCR
    # ----------------------------
    def ocr_image(self, img):
        results = self.reader.readtext(img, detail=0)
        equation = " ".join(results)

        # Normalization for SymPy
        equation = equation.replace("×", "*")
        equation = equation.replace("÷", "/")
        equation = equation.replace("^", "**")
        equation = equation.replace("ln", "log")
        equation = equation.replace("∫", "Integral")

        return equation

    # ----------------------------
    # SOLVER (Arithmetic, Algebra, Calculus)
    # ----------------------------
    def solve_expression(self, expr):
        try:
            x = sp.Symbol('x')

            # Integration
            if "Integral" in expr or "∫" in expr:
                expr = expr.replace("Integral", "")
                return sp.integrate(sp.sympify(expr), x)

            # Derivative
            if "d/dx" in expr or "derivative" in expr.lower():
                expr = expr.replace("d/dx", "")
                return sp.diff(sp.sympify(expr), x)

            # Algebraic Equation
            if "=" in expr:
                left, right = expr.split("=")
                eq = sp.Eq(sp.sympify(left), sp.sympify(right))
                return sp.solve(eq, x)

            # Arithmetic
            return sp.simplify(sp.sympify(expr))

        except Exception as e:
            return f"Error: {e}"

    # ----------------------------
    # RUN
    # ----------------------------
    def run(self):
        self.root.mainloop()
        self.camera.release()
        cv2.destroyAllWindows()


# ----------------------------
# MAIN
# ----------------------------
if __name__ == "__main__":
    app = HandwrittenMathSolver()
    app.run()
