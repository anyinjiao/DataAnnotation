import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


def parse_values(text):
    """
    Parse user-entered text into a float array.
    Supports comma / space / newline separated numbers.
    """
    text = text.replace(",", " ")
    parts = text.split()
    if not parts:
        return np.array([], dtype=np.float32)
    try:
        vals = np.array([float(p) for p in parts], dtype=np.float32)
    except ValueError:
        raise ValueError("Input contains non-numeric values.")
    return vals


class IllumCompareTool:
    def __init__(self, root):
        self.root = root
        root.title("luminance Comparison Tool")

        # Main layout frame
        main_frame = ttk.Frame(root, padding=10)
        main_frame.grid(row=0, column=0, sticky="nsew")
        root.rowconfigure(0, weight=1)
        root.columnconfigure(0, weight=1)

        # Left side frame (inputs)
        left_frame = ttk.Frame(main_frame)
        left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        # Right side frame (plot + results)
        right_frame = ttk.Frame(main_frame)
        right_frame.grid(row=0, column=1, sticky="nsew")
        main_frame.columnconfigure(1, weight=1)

        # ------------------------------
        # Original illuminance input box
        # ------------------------------
        orig_label = ttk.Label(left_frame, text="Original luminance Values (Real Scene):")
        orig_label.grid(row=0, column=0, sticky="w")
        self.orig_text = tk.Text(left_frame, width=30, height=6)
        self.orig_text.grid(row=1, column=0, sticky="nsew", pady=(0, 10))

        # ------------------------------
        # Adjusted illuminance input box
        # ------------------------------
        adj_label = ttk.Label(left_frame, text="Adjusted luminance Values (Screen Measurement):")
        adj_label.grid(row=2, column=0, sticky="w")
        self.adj_text = tk.Text(left_frame, width=30, height=6)
        self.adj_text.grid(row=3, column=0, sticky="nsew", pady=(0, 10))

        # ------------------------------
        # Parameter input section
        # ------------------------------
        params_frame = ttk.LabelFrame(left_frame, text="Current Parameters (Optional Record)")
        params_frame.grid(row=4, column=0, sticky="ew", pady=(5, 5))

        # Tk variables for parameters
        self.contrast_var = tk.DoubleVar(value=1.0)
        self.L_var = tk.DoubleVar(value=1.0)
        self.u_var = tk.DoubleVar(value=1.0)
        self.v_var = tk.DoubleVar(value=1.0)
        self.p_var = tk.DoubleVar(value=0.8)
        self.q_var = tk.DoubleVar(value=1.2)
        self.t_var = tk.DoubleVar(value=0.5)

        # Helper to create one parameter line
        def add_param(row, text, var):
            label = ttk.Label(params_frame, text=text)
            label.grid(row=row, column=0, sticky="w", padx=2, pady=2)
            entry = ttk.Entry(params_frame, textvariable=var, width=10)
            entry.grid(row=row, column=1, sticky="w", padx=2, pady=2)

        add_param(0, "contrast", self.contrast_var)
        add_param(1, "L_scale", self.L_var)
        add_param(2, "u_scale", self.u_var)
        add_param(3, "v_scale", self.v_var)
        add_param(4, "shadow p", self.p_var)
        add_param(5, "highlight q", self.q_var)
        add_param(6, "mid t", self.t_var)

        # ------------------------------
        # Buttons
        # ------------------------------
        btn_frame = ttk.Frame(left_frame)
        btn_frame.grid(row=5, column=0, sticky="ew", pady=(10, 0))

        update_btn = ttk.Button(btn_frame, text="Update / Compute", command=self.update_plot_and_stats)
        update_btn.grid(row=0, column=0, padx=5)

        clear_btn = ttk.Button(btn_frame, text="Clear Inputs", command=self.clear_inputs)
        clear_btn.grid(row=0, column=1, padx=5)

        # ------------------------------
        # Matplotlib figure for plotting
        # ------------------------------
        fig = Figure(figsize=(5, 4), dpi=100)
        self.ax = fig.add_subplot(111)
        self.ax.set_title("luminance Curve Comparison")
        self.ax.set_xlabel("Sample Index")
        self.ax.set_ylabel("luminance")

        self.canvas = FigureCanvasTkAgg(fig, master=right_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        # ------------------------------
        # Text box for computed results
        # ------------------------------
        self.result_text = tk.Text(right_frame, width=50, height=10, state="disabled")
        self.result_text.grid(row=1, column=0, sticky="ew", pady=(5, 0))

        right_frame.rowconfigure(0, weight=1)
        right_frame.rowconfigure(1, weight=0)
        right_frame.columnconfigure(0, weight=1)

    def clear_inputs(self):
        """Clear user inputs and reset the plot."""
        self.orig_text.delete("1.0", tk.END)
        self.adj_text.delete("1.0", tk.END)
        self.result_text.configure(state="normal")
        self.result_text.delete("1.0", tk.END)
        self.result_text.configure(state="disabled")

        self.ax.cla()
        self.ax.set_title("luminance Curve Comparison")
        self.ax.set_xlabel("Sample Index")
        self.ax.set_ylabel("luminance")
        self.canvas.draw()

    def update_plot_and_stats(self):
        """Parse inputs, compute error metrics, update the plot and result box."""
        try:
            orig_vals = parse_values(self.orig_text.get("1.0", tk.END))
            adj_vals = parse_values(self.adj_text.get("1.0", tk.END))
        except ValueError as e:
            messagebox.showerror("Parsing Error", str(e))
            return

        if orig_vals.size == 0 or adj_vals.size == 0:
            messagebox.showwarning("Missing Input", "Please enter values on both sides.")
            return

        if orig_vals.size != adj_vals.size:
            messagebox.showwarning(
                "Length Mismatch",
                f"Original count = {orig_vals.size}, Adjusted count = {adj_vals.size}\n"
                "Both lists must have the same number of entries."
            )
            return

        # ---- Compute metrics ----
        diff = adj_vals - orig_vals
        mse = np.mean(diff ** 2)
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(diff)))

        eps = 1e-6
        ratio = adj_vals / np.maximum(orig_vals, eps)
        mean_ratio = float(np.mean(ratio))
        min_ratio = float(np.min(ratio))
        max_ratio = float(np.max(ratio))

        # ---- Plot curves ----
        self.ax.cla()
        x = np.arange(orig_vals.size)
        self.ax.plot(x, orig_vals, marker="o", label="Original luminance")
        self.ax.plot(x, adj_vals, marker="s", label="Adjusted luminance")
        self.ax.set_title("luminance Curve Comparison")
        self.ax.set_xlabel("Sample Index")
        self.ax.set_ylabel("Illuminance")
        self.ax.legend()
        self.ax.grid(True, linestyle="--", alpha=0.3)
        self.canvas.draw()

        # ---- Update result text ----
        self.result_text.configure(state="normal")
        self.result_text.delete("1.0", tk.END)

        self.result_text.insert(tk.END, "=== Numerical Results ===\n")
        self.result_text.insert(tk.END, f"Sample count: {orig_vals.size}\n")
        self.result_text.insert(tk.END, f"RMSE: {rmse:.6f}\n")
        self.result_text.insert(tk.END, f"MAE : {mae:.6f}\n\n")

        self.result_text.insert(tk.END, "=== Ratio (Adjusted / Original) ===\n")
        self.result_text.insert(tk.END, f"Mean ratio: {mean_ratio:.6f}\n")
        self.result_text.insert(tk.END, f"Min ratio : {min_ratio:.6f}\n")
        self.result_text.insert(tk.END, f"Max ratio : {max_ratio:.6f}\n\n")

        self.result_text.insert(tk.END, "Per-sample ratios:\n")
        for i, r in enumerate(ratio):
            self.result_text.insert(tk.END, f"  Index {i}: ratio = {r:.6f}\n")

        self.result_text.insert(tk.END, "\n=== Current Parameters ===\n")
        self.result_text.insert(tk.END, f"contrast   = {self.contrast_var.get():.6f}\n")
        self.result_text.insert(tk.END, f"L_scale    = {self.L_var.get():.6f}\n")
        self.result_text.insert(tk.END, f"u_scale    = {self.u_var.get():.6f}\n")
        self.result_text.insert(tk.END, f"v_scale    = {self.v_var.get():.6f}\n")
        self.result_text.insert(tk.END, f"shadow p   = {self.p_var.get():.6f}\n")
        self.result_text.insert(tk.END, f"highlight q= {self.q_var.get():.6f}\n")
        self.result_text.insert(tk.END, f"mid t      = {self.t_var.get():.6f}\n")

        self.result_text.configure(state="disabled")


if __name__ == "__main__":
    root = tk.Tk()
    app = IllumCompareTool(root)
    root.mainloop()
