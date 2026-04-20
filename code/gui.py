import os
import tempfile
import threading
import time

import joblib
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
import ttkbootstrap as ttk
from PIL import Image, ImageTk
import noisereduce as nr
from scipy.ndimage import gaussian_filter1d, median_filter

from config import OUTPUT_DIR, N_MFCC, FEATURE_NAMES
from data_processing import process_files


class TemperaturePredictionGUI:
    def __init__(self, root: ttk.Window) -> None:
        self.root = root
        self.root.title("Temperature Prediction from Audio")
        self.root.geometry("1200x1000")
        self.style = ttk.Style(theme="litera")
        self.style.configure("TButton", font=("Helvetica", 11), padding=10)
        self.style.configure("TLabel", font=("Helvetica", 11))
        self.style.configure("TLabelframe.Label", font=("Helvetica", 12, "bold"))
        self.style.configure("TProgressbar", thickness=20)

        self.main_frame = ttk.Frame(self.root, padding="20 20 20 20")
        self.main_frame.grid(row=0, column=0, sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        self.left_panel = ttk.Frame(self.main_frame)
        self.left_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 20))

        self.right_panel = ttk.Frame(self.main_frame)
        self.right_panel.grid(row=0, column=1, sticky="nsew")
        self.main_frame.columnconfigure(0, weight=1)
        self.main_frame.columnconfigure(1, weight=2)

        self.viz_canvas = tk.Canvas(self.right_panel, bg="#ffffff")
        self.viz_scrollbar = ttk.Scrollbar(self.right_panel, orient="vertical", command=self.viz_canvas.yview)
        self.viz_frame = ttk.Frame(self.viz_canvas)
        self.viz_frame.bind("<Configure>", lambda e: self.viz_canvas.configure(scrollregion=self.viz_canvas.bbox("all")))
        self.viz_canvas.create_window((0, 0), window=self.viz_frame, anchor="nw")
        self.viz_canvas.configure(yscrollcommand=self.viz_scrollbar.set)
        self.viz_canvas.pack(side="left", fill="both", expand=True)
        self.viz_scrollbar.pack(side="right", fill="y")

        ttk.Label(
            self.left_panel, text="Predict Temperature from Audio",
            font=("Helvetica", 18, "bold"), anchor="center", bootstyle="primary"
        ).grid(row=0, column=0, pady=(0, 20))

        self.file_frame = ttk.LabelFrame(self.left_panel, text="Audio File", padding=15, bootstyle="default")
        self.file_frame.grid(row=1, column=0, sticky="ew", pady=10)

        ttk.Button(self.file_frame, text="Select .wav File", command=self.select_file, bootstyle="primary"
                   ).grid(row=0, column=0, padx=10, pady=10, sticky="w")

        ttk.Label(self.file_frame, text="Sampling Rate (Hz):", font=("Helvetica", 10)
                  ).grid(row=1, column=0, padx=10, pady=5, sticky="w")
        self.sr_var = tk.StringVar(value="44100")
        ttk.Combobox(
            self.file_frame, textvariable=self.sr_var,
            values=["22050", "44100", "48000"], width=10, state="readonly"
        ).grid(row=1, column=0, padx=(150, 10), pady=5, sticky="w")

        self.file_label = ttk.Label(self.file_frame, text="No file selected",
                                    wraplength=350, font=("Helvetica", 10), bootstyle="secondary")
        self.file_label.grid(row=2, column=0, padx=10, pady=5)

        self.predict_button = ttk.Button(
            self.left_panel, text="Predict Temperature",
            command=self.start_prediction, state=tk.DISABLED, bootstyle="success"
        )
        self.predict_button.grid(row=2, column=0, pady=15)

        self.progress_frame = ttk.LabelFrame(self.left_panel, text="Progress", padding=15, bootstyle="default")
        self.progress_frame.grid(row=3, column=0, sticky="ew", pady=10)

        self.progress_label = ttk.Label(self.progress_frame, text="Ready", font=("Helvetica", 10), bootstyle="info")
        self.progress_label.grid(row=0, column=0, padx=10, pady=5)

        self.progress = ttk.Progressbar(
            self.progress_frame, orient="horizontal", length=350, mode="determinate", bootstyle="success"
        )
        self.progress.grid(row=1, column=0, padx=10, pady=5)

        self.log_frame = ttk.LabelFrame(self.left_panel, text="Processing Log", padding=15, bootstyle="default")
        self.log_frame.grid(row=4, column=0, sticky="ew", pady=10)

        self.log_text = tk.Text(
            self.log_frame, height=8, width=40, font=("Helvetica", 10),
            wrap="word", bg="#f8f9fa", relief="flat", borderwidth=1
        )
        self.log_text.grid(row=0, column=0, padx=10, pady=5)
        log_scrollbar = ttk.Scrollbar(self.log_frame, orient="vertical", command=self.log_text.yview)
        log_scrollbar.grid(row=0, column=1, sticky="ns")
        self.log_text.config(yscrollcommand=log_scrollbar.set)

        self.result_label = ttk.Label(self.left_panel, text="", font=("Helvetica", 16, "bold"), bootstyle="primary")
        self.result_label.grid(row=5, column=0, pady=20)

        self.visualizations_frame = ttk.LabelFrame(self.viz_frame, text="Audio Visualizations", padding=15, bootstyle="default")
        self.visualizations_frame.grid(row=0, column=0, sticky="ew", pady=10)

        self.original_spectrogram_label = ttk.Label(self.visualizations_frame, text="Original Spectrogram", anchor="center", font=("Helvetica", 10, "italic"))
        self.original_spectrogram_label.grid(row=0, column=0, pady=10)
        self.processed_spectrogram_label = ttk.Label(self.visualizations_frame, text="Noise-Reduced Spectrogram", anchor="center", font=("Helvetica", 10, "italic"))
        self.processed_spectrogram_label.grid(row=1, column=0, pady=10)
        self.original_waveform_label = ttk.Label(self.visualizations_frame, text="Original Waveform", anchor="center", font=("Helvetica", 10, "italic"))
        self.original_waveform_label.grid(row=2, column=0, pady=10)
        self.processed_waveform_label = ttk.Label(self.visualizations_frame, text="Noise-Reduced Waveform", anchor="center", font=("Helvetica", 10, "italic"))
        self.processed_waveform_label.grid(row=3, column=0, pady=10)
        self.feature_importance_label = ttk.Label(self.visualizations_frame, text="Feature Importance", anchor="center", font=("Helvetica", 10, "italic"))
        self.feature_importance_label.grid(row=4, column=0, pady=10)

        self.selected_file: str | None = None
        self._image_refs: list = []
        self._temp_dir = tempfile.mkdtemp()

        model_path = os.path.join(OUTPUT_DIR, "final_temperature_model.joblib")
        try:
            self.model = joblib.load(model_path)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {e}")
            self.root.quit()

        noise_config_path = os.path.join(OUTPUT_DIR, "best_noise_config.joblib")
        try:
            self.noise_config = joblib.load(noise_config_path)
        except Exception as e:
            messagebox.showwarning("Warning", f"Could not load noise config: {e}\nProceeding without noise reduction.")
            self.noise_config = None

    def _temp_path(self, name: str) -> str:
        return os.path.join(self._temp_dir, name)

    def select_file(self) -> None:
        file_path = filedialog.askopenfilename(filetypes=[("WAV files", "*.wav")])
        if file_path:
            self.selected_file = file_path
            self.file_label.config(text=f"Selected: {os.path.basename(file_path)}")
            self.predict_button.config(state=tk.NORMAL)
            self.progress["value"] = 0
            self.progress_label.config(text="Ready")
            self.log_text.delete(1.0, tk.END)
            for lbl in (self.original_spectrogram_label, self.processed_spectrogram_label,
                        self.original_waveform_label, self.processed_waveform_label,
                        self.feature_importance_label):
                lbl.config(image="", text=lbl.cget("text"))
            self.result_label.config(text="")
            self._image_refs.clear()
        else:
            self.file_label.config(text="No file selected")
            self.predict_button.config(state=tk.DISABLED)

    def _create_spectrogram(self, y: np.ndarray, sr: int, filename: str, title: str) -> str:
        path = self._temp_path(filename)
        plt.figure(figsize=(6, 4))
        librosa.display.specshow(librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max), sr=sr, x_axis="time", y_axis="hz")
        plt.colorbar(format="%+2.0f dB")
        plt.title(title, fontsize=12)
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        return path

    def _create_waveform(self, y: np.ndarray, sr: int, filename: str, title: str) -> str:
        path = self._temp_path(filename)
        plt.figure(figsize=(6, 4))
        librosa.display.waveshow(y, sr=sr, color="#3498db")
        plt.title(title, fontsize=12)
        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude")
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        return path

    def _create_feature_importance(self, importances: np.ndarray, filename: str) -> str:
        path = self._temp_path(filename)
        n = min(len(FEATURE_NAMES), 10)
        indices = np.argsort(importances)[::-1]
        plt.figure(figsize=(8, 5))
        plt.barh(range(n), importances[indices][:n][::-1], align="center", color="#3498db")
        plt.yticks(range(n), np.array(FEATURE_NAMES)[indices][:n][::-1], fontsize=10)
        plt.title("Feature Importance", fontsize=14)
        plt.xlabel("Importance", fontsize=12)
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        return path

    def _load_image(self, path: str, size: tuple) -> ImageTk.PhotoImage:
        img = Image.open(path).resize(size, Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        self._image_refs.append(photo)
        return photo

    def _apply_noise_reduction(self, y: np.ndarray, sr: int) -> np.ndarray:
        if self.noise_config is None:
            return y
        method = self.noise_config.get("method")
        try:
            if method == "noisereduce":
                params = {k: v for k, v in self.noise_config.items() if k != "method"}
                return nr.reduce_noise(y=y, sr=sr, **params)
            if method == "gaussian":
                return gaussian_filter1d(y, sigma=self.noise_config.get("sigma", 2))
            if method == "median":
                return median_filter(y, size=self.noise_config.get("size", 3))
        except Exception as e:
            print(f"Noise reduction error: {e}. Using original audio.")
        return y

    def _log(self, text: str) -> None:
        self.root.after(0, lambda: (self.log_text.insert(tk.END, text + "\n"), self.log_text.see(tk.END)))

    def _set_progress(self, value: int, label: str) -> None:
        self.root.after(0, lambda: self.progress.config(value=value))
        self.root.after(0, lambda: self.progress_label.config(text=label))

    def start_prediction(self) -> None:
        if not self.selected_file:
            messagebox.showwarning("Warning", "Please select a .wav file first.")
            return
        self.predict_button.config(state=tk.DISABLED)
        self.log_text.delete(1.0, tk.END)
        threading.Thread(target=self._predict_temperature, daemon=True).start()

    def _predict_temperature(self) -> None:
        try:
            t0 = time.time()
            self._set_progress(0, "Loading file...")
            self._log("Loading audio file...")

            sr = int(self.sr_var.get())
            y, sr = librosa.load(self.selected_file, sr=sr)
            y_processed = self._apply_noise_reduction(y, sr)

            self._set_progress(20, "Creating visualizations...")
            self._log(f"Generating spectrograms at {sr} Hz...")

            for path, lbl, size in [
                (self._create_spectrogram(y, sr, "orig_spec.png", "Original Spectrogram"), self.original_spectrogram_label, (400, 250)),
                (self._create_spectrogram(y_processed, sr, "proc_spec.png", "Noise-Reduced Spectrogram"), self.processed_spectrogram_label, (400, 250)),
                (self._create_waveform(y, sr, "orig_wave.png", "Original Waveform"), self.original_waveform_label, (400, 250)),
                (self._create_waveform(y_processed, sr, "proc_wave.png", "Noise-Reduced Waveform"), self.processed_waveform_label, (400, 250)),
            ]:
                photo = self._load_image(path, size)
                self.root.after(0, lambda l=lbl, p=photo: l.config(image=p, text=""))

            self._set_progress(33, "Processing audio...")
            self._log("Extracting features...")

            X, _, _, _ = process_files(
                [self.selected_file], noise_config=self.noise_config,
                augmentation_strategy=None, is_train=False, extract_temperature=False,
            )
            if X.shape[0] == 0:
                self.root.after(0, lambda: messagebox.showerror("Error", "Failed to process audio file."))
                self._set_progress(0, "Ready")
                self.root.after(0, lambda: self.predict_button.config(state=tk.NORMAL))
                return

            self._log(f"Audio processing: {time.time() - t0:.2f}s")

            t1 = time.time()
            self._set_progress(66, "Predicting temperature...")
            self._log("Running model prediction...")

            temperature = self.model.predict(X)[0]

            self._set_progress(80, "Analyzing feature importance...")
            rf = self.model.named_steps["rf"]
            importance_path = self._create_feature_importance(rf.feature_importances_, "feat_imp.png")
            feat_photo = self._load_image(importance_path, (600, 350))
            self.root.after(0, lambda p=feat_photo: self.feature_importance_label.config(image=p, text=""))

            self._log(f"Prediction: {time.time() - t1:.2f}s | Total: {time.time() - t0:.2f}s")
            self._set_progress(100, "Completed!")
            self._log("Done.")
            self.root.after(0, lambda: self.result_label.config(text=f"Predicted Temperature: {temperature:.2f} °C"))
            self.root.after(0, lambda: self.predict_button.config(state=tk.NORMAL))

        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", f"Prediction failed: {e}"))
            self._set_progress(0, "Ready")
            self.root.after(0, lambda: self.result_label.config(text=""))
            self.root.after(0, lambda: self.predict_button.config(state=tk.NORMAL))

    def run(self) -> None:
        self.root.mainloop()


if __name__ == "__main__":
    root = ttk.Window()
    TemperaturePredictionGUI(root).run()
