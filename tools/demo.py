"""Local Tk image picker for the trained project detector."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from ultralytics import YOLO

base = Path(__file__).resolve().parents[1]
model = YOLO(str(base/'best (1).pt'))
window = tk.Tk()
window.title("Fire and smoke | YOLOv8n")
window.geometry("850x650")
status = tk.StringVar(value="Select a new photo. Results are experimental.")
def choose():
    name = filedialog.askopenfilename(filetypes=[("Images","*.jpg *.jpeg *.png *.webp")])
    if not name:
        return
    try:
        status.set("Processing image…")
        window.update_idletasks()
        result = model.predict(name, imgsz=640, conf=0.20, augment=False, verbose=False)[0]
        im = Image.fromarray(result.plot()[:,:,::-1].copy())
        im.thumbnail((820,525))
        panel.image = ImageTk.PhotoImage(im)
        panel.configure(image=panel.image)
        status.set(f"{Path(name).name}   |   {len(result.boxes)} detections   |   Confidence ≥ 0.20")
    except Exception as exc:
        status.set("Could not process image")
        messagebox.showerror("Inference error",str(exc))
tk.Button(window,text="Choose image",command=choose).pack(pady=10)
tk.Label(window,textvariable=status).pack()
panel = tk.Label(window)
panel.pack(expand=True)
tk.Label(window,text="Research prototype. A missed detection does not establish safety.").pack(pady=6)
window.mainloop()
