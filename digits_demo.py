import tkinter as tk
from pathlib import Path

import numpy as np
import joblib
from sklearn.datasets import fetch_openml
from sklearn.neural_network import MLPClassifier


CANVAS_SIZE = 280
IMAGE_SIZE = 56
DIGIT_SIZE = 28
BRUSH_RADIUS = 2
MODEL_CACHE_PATH = (
    Path.home() / ".cache" / "digits_demo" / "mnist_mlp_28_v1.joblib"
)
APP_WIDTH = 660
APP_HEIGHT = 420
DRAW_LEFT = 20
DRAW_TOP = 70
DRAW_RIGHT = DRAW_LEFT + CANVAS_SIZE
DRAW_BOTTOM = DRAW_TOP + CANVAS_SIZE
BAR_LEFT = 390
BAR_WIDTH = 160


def train_model():
    if MODEL_CACHE_PATH.exists():
        print("正在加载已保存的 MNIST 模型...")
        return joblib.load(MODEL_CACHE_PATH)

    print("正在加载 MNIST 数据（首次运行需要联网下载）...")
    mnist = fetch_openml(
        data_id=554,
        as_frame=False,
        parser="liac-arff",
    )
    images = mnist.data[:60000].reshape(-1, DIGIT_SIZE, DIGIT_SIZE)
    training_images = np.stack(
        [prepare_digit_image(image) for image in images]
    )
    print("正在使用 60,000 张图像训练模型...")
    model = MLPClassifier(
        hidden_layer_sizes=(128,),
        batch_size=256,
        max_iter=20,
        early_stopping=True,
        n_iter_no_change=3,
        random_state=42,
        tol=0.001,
    )
    model.fit(
        training_images.reshape(-1, DIGIT_SIZE * DIGIT_SIZE) / 255.0,
        mnist.target[:60000].astype(np.uint8),
    )
    MODEL_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_CACHE_PATH)
    print(f"模型训练完成，已保存到：{MODEL_CACHE_PATH}")
    return model


def resize_to_digit_size(image):
    y = np.linspace(0, image.shape[0] - 1, DIGIT_SIZE)
    x = np.linspace(0, image.shape[1] - 1, DIGIT_SIZE)
    y0 = np.floor(y).astype(int)
    y1 = np.minimum(y0 + 1, image.shape[0] - 1)
    x0 = np.floor(x).astype(int)
    x1 = np.minimum(x0 + 1, image.shape[1] - 1)
    y_weight = (y - y0)[:, np.newaxis]
    x_weight = (x - x0)[np.newaxis, :]

    top = (
        image[y0[:, np.newaxis], x0[np.newaxis, :]] * (1 - x_weight)
        + image[y0[:, np.newaxis], x1[np.newaxis, :]] * x_weight
    )
    bottom = (
        image[y1[:, np.newaxis], x0[np.newaxis, :]] * (1 - x_weight)
        + image[y1[:, np.newaxis], x1[np.newaxis, :]] * x_weight
    )
    return top * (1 - y_weight) + bottom * y_weight


def prepare_digit_image(image):
    image = np.asarray(image, dtype=np.float32)
    rows, columns = np.nonzero(image)
    if len(rows) == 0:
        return np.zeros((DIGIT_SIZE, DIGIT_SIZE), dtype=np.float32)

    top, bottom = rows.min(), rows.max() + 1
    left, right = columns.min(), columns.max() + 1
    cropped = image[top:bottom, left:right]
    height, width = cropped.shape
    side = max(height, width)
    padding = max(1, round(side / 6))
    padded_side = side + 2 * padding
    square = np.zeros((padded_side, padded_side), dtype=np.float32)
    offset_y = (padded_side - height) // 2
    offset_x = (padded_side - width) // 2
    square[offset_y : offset_y + height, offset_x : offset_x + width] = cropped
    return resize_to_digit_size(square)


def canvas_to_features(ink):
    return prepare_digit_image(ink).reshape(1, DIGIT_SIZE * DIGIT_SIZE) / 255.0


class DigitDrawingApp:
    def __init__(self, root, model):
        self.root = root
        self.model = model
        self.ink = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
        self.last_point = None
        self.trackpad_mode = False
        self.trackpad_poll_id = None
        self.trackpad_poll_count = 0

        root.title("手写数字识别 - 按 D 写字")
        root.resizable(False, False)
        root.bind_all("<KeyPress-d>", self.toggle_trackpad_mode)
        root.bind_all("<KeyPress-D>", self.toggle_trackpad_mode)
        root.bind_all("<KeyPress-c>", self.clear)
        root.bind_all("<KeyPress-C>", self.clear)

        self.canvas = tk.Canvas(
            root,
            width=APP_WIDTH,
            height=APP_HEIGHT,
            background="#f3f3f3",
            highlightthickness=0,
            cursor="crosshair",
        )
        self.canvas.pack()
        self.canvas.create_text(
            20,
            28,
            text="按 D 开启/停止触控板书写，移动光标即可画；按 C 清除",
            anchor="w",
            fill="#111111",
            font=("Arial", 13),
        )
        self.canvas.create_rectangle(
            DRAW_LEFT,
            DRAW_TOP,
            DRAW_RIGHT,
            DRAW_BOTTOM,
            fill="white",
            outline="#888888",
            width=1,
        )
        self.canvas.create_text(
            330,
            72,
            text="各数字的预测概率",
            anchor="w",
            fill="#111111",
            font=("Arial", 14, "bold"),
        )
        self.prediction_item = self.canvas.create_text(
            330,
            101,
            text="最可能的数字：—",
            anchor="w",
            fill="#111111",
            font=("Arial", 15, "bold"),
        )

        self.probability_items = {}
        for digit in range(10):
            y = 137 + digit * 22
            self.canvas.create_text(
                330,
                y,
                text=str(digit),
                anchor="w",
                fill="#111111",
                font=("Arial", 12),
            )
            self.canvas.create_rectangle(
                BAR_LEFT,
                y - 7,
                BAR_LEFT + BAR_WIDTH,
                y + 7,
                fill="#dddddd",
                outline="",
            )
            bar = self.canvas.create_rectangle(
                BAR_LEFT,
                y - 7,
                BAR_LEFT,
                y + 7,
                fill="#2878c8",
                outline="",
            )
            percent = self.canvas.create_text(
                565,
                y,
                text="0.0%",
                anchor="w",
                fill="#111111",
                font=("Arial", 11),
            )
            self.probability_items[digit] = (bar, percent)

        self.canvas.create_rectangle(
            20,
            375,
            100,
            407,
            fill="#e1e1e1",
            outline="#888888",
            tags=("clear_button",),
        )
        self.canvas.create_text(
            60,
            391,
            text="清除 (C)",
            fill="#111111",
            font=("Arial", 12),
            tags=("clear_button",),
        )
        self.status_item = self.canvas.create_text(
            120,
            391,
            text="触控板书写：关闭",
            anchor="w",
            fill="#111111",
            font=("Arial", 12),
        )

        self.canvas.bind("<Button-1>", self.canvas_click)
        self.canvas.bind("<B1-Motion>", self.continue_stroke)
        self.canvas.bind("<ButtonRelease-1>", self.end_stroke)

    def toggle_trackpad_mode(self, _event):
        self.trackpad_mode = not self.trackpad_mode
        self.last_point = None
        status = "开启" if self.trackpad_mode else "关闭"
        self.canvas.itemconfigure(self.status_item, text=f"触控板书写：{status}")
        if self.trackpad_mode:
            self.root.title("手写数字识别 - 触控板开启：请移入左侧白框")
            self.trackpad_poll()
        elif self.trackpad_poll_id is not None:
            self.root.title("手写数字识别 - 按 D 写字")
            self.root.after_cancel(self.trackpad_poll_id)
            self.trackpad_poll_id = None
        return "break"

    def trackpad_poll(self):
        if not self.trackpad_mode:
            return

        x = self.canvas.winfo_pointerx() - self.canvas.winfo_rootx()
        y = self.canvas.winfo_pointery() - self.canvas.winfo_rooty()
        point = self.get_draw_point(x, y)
        if point is None:
            self.trackpad_poll_count += 1
            if self.trackpad_poll_count % 6 == 0:
                self.root.title(
                    "手写数字识别 - 触控板开启："
                    f"指针位置 ({x}, {y})，请移入左侧白框"
                )
            if self.last_point is not None:
                self.root.title("手写数字识别 - 触控板开启：请移入左侧白框")
            self.last_point = None
        elif point != self.last_point:
            if self.last_point is None:
                self.draw_segment(*point, *point)
                self.root.title("手写数字识别 - 已检测到触控板输入")
            else:
                x1, y1 = self.last_point
                self.draw_segment(x1, y1, *point)
            self.last_point = point

        self.trackpad_poll_id = self.root.after(30, self.trackpad_poll)

    def get_draw_point(self, x, y):
        if not (DRAW_LEFT <= x <= DRAW_RIGHT and DRAW_TOP <= y <= DRAW_BOTTOM):
            return None
        return x - DRAW_LEFT, y - DRAW_TOP

    def canvas_click(self, event):
        if 20 <= event.x <= 100 and 375 <= event.y <= 407:
            self.clear()
            return

        point = self.get_draw_point(event.x, event.y)
        if point is None:
            return
        self.last_point = point
        self.draw_segment(*point, *point)

    def continue_stroke(self, event):
        if self.last_point is None:
            return

        point = self.get_draw_point(event.x, event.y)
        if point is None:
            self.last_point = None
            return

        x1, y1 = self.last_point
        self.draw_segment(x1, y1, *point)
        self.last_point = point

    def end_stroke(self, _event):
        self.last_point = None

    def draw_segment(self, x1, y1, x2, y2):
        x1 += DRAW_LEFT
        y1 += DRAW_TOP
        x2 += DRAW_LEFT
        y2 += DRAW_TOP
        if (x1, y1) == (x2, y2):
            radius = 9
            self.canvas.create_oval(
                x1 - radius,
                y1 - radius,
                x1 + radius,
                y1 + radius,
                fill="black",
                outline="black",
                tags=("ink",),
            )
        else:
            self.canvas.create_line(
                x1,
                y1,
                x2,
                y2,
                fill="black",
                width=18,
                capstyle=tk.ROUND,
                joinstyle=tk.ROUND,
                smooth=True,
                tags=("ink",),
            )

        scale = IMAGE_SIZE / CANVAS_SIZE
        start_x, start_y = (x1 - DRAW_LEFT) * scale, (y1 - DRAW_TOP) * scale
        end_x, end_y = (x2 - DRAW_LEFT) * scale, (y2 - DRAW_TOP) * scale
        distance = np.hypot(end_x - start_x, end_y - start_y)
        steps = max(int(distance * 2), 1)

        for fraction in np.linspace(0, 1, steps + 1):
            center_x = round(start_x + (end_x - start_x) * fraction)
            center_y = round(start_y + (end_y - start_y) * fraction)
            for offset_y in range(-BRUSH_RADIUS, BRUSH_RADIUS + 1):
                for offset_x in range(-BRUSH_RADIUS, BRUSH_RADIUS + 1):
                    if offset_x**2 + offset_y**2 > BRUSH_RADIUS**2:
                        continue
                    pixel_x = center_x + offset_x
                    pixel_y = center_y + offset_y
                    if 0 <= pixel_x < IMAGE_SIZE and 0 <= pixel_y < IMAGE_SIZE:
                        self.ink[pixel_y, pixel_x] = 255

        self.update_prediction()

    def update_prediction(self):
        features = canvas_to_features(self.ink)
        probabilities = self.model.predict_proba(features)[0]
        classes = self.model.classes_
        best_index = int(np.argmax(probabilities))
        best_digit = int(classes[best_index])
        self.canvas.itemconfigure(
            self.prediction_item,
            text=f"最可能的数字：{best_digit}",
        )

        for digit, probability in zip(classes, probabilities):
            digit = int(digit)
            percent = probability * 100
            bar, percent_item = self.probability_items[digit]
            y = 137 + digit * 22
            self.canvas.coords(
                bar,
                BAR_LEFT,
                y - 7,
                BAR_LEFT + BAR_WIDTH * probability,
                y + 7,
            )
            self.canvas.itemconfigure(percent_item, text=f"{percent:.1f}%")

    def clear(self, _event=None):
        self.canvas.delete("ink")
        self.ink.fill(0)
        self.last_point = None
        self.canvas.itemconfigure(self.prediction_item, text="最可能的数字：—")
        for digit in range(10):
            bar, percent_item = self.probability_items[digit]
            y = 137 + digit * 22
            self.canvas.coords(bar, BAR_LEFT, y - 7, BAR_LEFT, y + 7)
            self.canvas.itemconfigure(percent_item, text="0.0%")


def main():
    model = train_model()
    root = tk.Tk()
    DigitDrawingApp(root, model)
    root.mainloop()


if __name__ == "__main__":
    main()
