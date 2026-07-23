import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import threading
import os

from src.main_pipeline import run_pipeline


class App:

    def __init__(self, root):
        self.root = root
        self.root.title("Major project")
        self.root.geometry("900x900")

        self.video_path = None

        
        tk.Button(root, text="Select Video", command=self.select_video, width=20).pack(pady=10)
        tk.Button(root, text="Run Analysis", command=self.run_analysis, width=20).pack(pady=5)

        self.status = tk.Label(root, text="Status: Idle", fg="blue")
        self.status.pack(pady=5)

       
        self.text = tk.Text(root, height=18, width=100)
        self.text.pack(pady=10)

        self.img_audio = tk.Label(root)
        self.img_audio.pack()

        self.img_video = tk.Label(root)
        self.img_video.pack()

        self.img_lag = tk.Label(root)
        self.img_lag.pack()

    def select_video(self):
        path = filedialog.askopenfilename(
            filetypes=[("Video Files", "*.mp4 *.avi *.mov")]
        )
        if path:
            self.video_path = path
            self.status.config(text=f"Selected: {os.path.basename(path)}")

    def run_analysis(self):
        if not self.video_path:
            self.status.config(text="Select a video first")
            return

        self.status.config(text="Processing...")
        threading.Thread(target=self.process).start()

    def process(self):
        result = run_pipeline(video_path=self.video_path, save_outputs=True)

        if result is None:
            self.status.config(text="Failed")
            return

        self.text.delete("1.0", tk.END)

        
        self.text.insert(tk.END, "===== ANALYSIS REPORT =====\n\n")

        self.text.insert(tk.END, f"Audio Length: {result['audio_length']}\n")
        self.text.insert(tk.END, f"Video Length: {result['video_length']}\n\n")

        self.text.insert(tk.END, "--- AUDIO ---\n")
        self.text.insert(tk.END, f"Mean: {round(result['audio_mean'],5)}\n")
        self.text.insert(tk.END, f"Std:  {round(result['audio_std'],5)}\n\n")

        self.text.insert(tk.END, "--- VIDEO ---\n")
        self.text.insert(tk.END, f"Mean: {round(result['video_mean'],5)}\n")
        self.text.insert(tk.END, f"Std:  {round(result['video_std'],5)}\n\n")

        self.text.insert(tk.END, "--- SYNCHRONIZATION ---\n")
        self.text.insert(tk.END, f"Max Correlation: {round(result['max_correlation'],5)}\n")
        self.text.insert(tk.END, f"Best Lag: {result['best_lag']}\n\n")

        self.text.insert(tk.END, "Lag Analysis:\n")
        for lag, corr in zip(result["lag_values"], result["corr_values"]):
            self.text.insert(tk.END, f" Lag {lag:>3} → {round(corr,5)}\n")

        self.text.insert(tk.END, "\n===== INTERPRETATION =====\n")

        if result["max_correlation"] > 0.3 and abs(result["best_lag"]) <= 2:
            self.text.insert(tk.END, "✔ Strong synchronization (likely real)\n")
        else:
            self.text.insert(tk.END, "Weak and shifted synchronization \n")

       
        try:
            audio_img = Image.open("data/graphs/audio_signal.png").resize((400,150))
            video_img = Image.open("data/graphs/video_motion.png").resize((400,150))
            lag_img   = Image.open("data/graphs/lag_correlation.png").resize((400,150))

            audio_img = ImageTk.PhotoImage(audio_img)
            video_img = ImageTk.PhotoImage(video_img)
            lag_img   = ImageTk.PhotoImage(lag_img)

            self.img_audio.config(image=audio_img)
            self.img_audio.image = audio_img

            self.img_video.config(image=video_img)
            self.img_video.image = video_img

            self.img_lag.config(image=lag_img)
            self.img_lag.image = lag_img

        except Exception as e:
            print("Graph load error:", e)

        self.status.config(text="Done")


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()