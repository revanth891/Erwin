"""
Tkinter terminal-style front-end for ERWIN.

Hosts the user input field, spawns the Flask audio-to-face backend as a
child process on launch, and delegates each conversation turn to a
worker thread so the user interface stays responsive while the LLM,
TTS and animation pipelines run in the background.
"""

import tkinter as tk
from threading import Thread
import pygame
import warnings
import time
import subprocess
import os
import sys

warnings.filterwarnings(
    "ignore", 
    message="Couldn't find ffmpeg or avconv - defaulting to ffmpeg, but may not work"
)

from utils.llm.llm_initialiser import initialize_system
from utils.llm.turn_processing import process_turn
from config import BASE_SYSTEM_MESSAGE, get_llm_config

try:
    from utils.vector_db.vector_db import vector_db
except ImportError:
    vector_db = None

class ErwinApp:
    def __init__(self, root):
        self.root = root
        self.root.title("ERWIN TERMINAL")
        self.root.configure(bg="black")
        self.root.geometry("700x500")

        # Start API Subprocess silently
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        # Hide the console window for the subprocess if on Windows
        startupinfo = None
        if os.name == 'nt':
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

        self.api_process = subprocess.Popen(
            [sys.executable, "erwin_all_in_one.py"], 
            cwd=script_dir,
            startupinfo=startupinfo
        )
        
        # ASCII Banner
        self.ascii_art = r"""
  ______  _____  __          __ _____  _   _ 
 |  ____||  __ \ \ \        / /|_   _|| \ | |
 | |__   | |__) | \ \  /\  / /   | |  |  \| |
 |  __|  |  _  /   \ \/  \/ /    | |  | . ` |
 | |____ | | \ \    \  /\  /    _| |_ | |\  |
 |______||_|  \_\    \/  \/    |_____||_| \_|
        """
        self.banner = tk.Label(
            self.root, 
            text=self.ascii_art, 
            font=("Courier", 12, "bold"), 
            bg="black", 
            fg="#00FF41", 
            justify="left"
        )
        self.banner.pack(pady=30)

        # Status Label
        self.status_var = tk.StringVar(value="[SYSTEM] Starting API server and LLM queues... Please wait.")
        self.status_label = tk.Label(
            self.root, 
            textvariable=self.status_var, 
            font=("Courier", 10), 
            bg="black", 
            fg="#00FF41"
        )
        self.status_label.pack(pady=10)

        # Input Frame
        self.input_frame = tk.Frame(self.root, bg="black")
        self.input_frame.pack(side="bottom", fill="x", pady=40, padx=40)

        # Prompt Label
        self.prompt_label = tk.Label(
            self.input_frame, 
            text="> ", 
            font=("Courier", 16, "bold"), 
            bg="black", 
            fg="#00FF41"
        )
        self.prompt_label.pack(side="left")

        # Entry Box
        self.entry = tk.Entry(
            self.input_frame, 
            font=("Courier", 14), 
            bg="#0a0a0a", 
            fg="#00FF41", 
            insertbackground="#00FF41", 
            borderwidth=0, 
            highlightthickness=1, 
            highlightcolor="#00FF41", 
            highlightbackground="#333333"
        )
        self.entry.pack(side="left", fill="x", expand=True, ipady=8, padx=5)
        self.entry.bind("<Return>", self.on_submit)
        
        # Disable entry until backend initializes
        self.entry.config(state="disabled")

        # Initialize Livelink and LLM queues in background to prevent UI block
        Thread(target=self.initialize_backend).start()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def initialize_backend(self):
        try:
            self.system_objects = initialize_system()
            self.py_face = self.system_objects['py_face']
            self.socket_connection = self.system_objects['socket_connection']
            self.full_history = self.system_objects['full_history']
            self.chat_history = self.system_objects['chat_history']
            self.chunk_queue = self.system_objects['chunk_queue']
            self.audio_queue = self.system_objects['audio_queue']
            self.tts_worker_thread = self.system_objects['tts_worker_thread']
            self.audio_worker_thread = self.system_objects['audio_worker_thread']
            self.default_animation_thread = self.system_objects['default_animation_thread']
            
            self.llm_config = get_llm_config(system_message=BASE_SYSTEM_MESSAGE)
            
            self.status_var.set("[SYSTEM] Ready! Chat with ERWIN.")
            self.root.after(0, lambda: self.entry.config(state="normal"))
            self.root.after(0, lambda: self.entry.focus())
        except Exception as e:
            self.status_var.set(f"[ERROR] Initialization Error: {e}")

    def on_submit(self, event):
        text_input = self.entry.get().strip()
        if not text_input:
            return
            
        self.entry.delete(0, tk.END)
        self.entry.config(state="disabled")
        self.status_var.set(f"[PROCESSING] Sending to LLM: '{text_input[:30]}...'")

        # Run generation in a separate thread so GUI doesn't freeze
        Thread(target=self.process_text, args=(text_input,)).start()

    def process_text(self, text_input):
        try:
            self.chat_history = process_turn(
                text_input, 
                self.chat_history, 
                self.full_history, 
                self.llm_config, 
                self.chunk_queue, 
                self.audio_queue, 
                vector_db, 
                base_system_message=BASE_SYSTEM_MESSAGE
            )
            self.update_status("[SYSTEM] Ready.")
        except Exception as e:
            self.update_status(f"[ERROR] {e}")
        finally:
            self.root.after(0, lambda: self.entry.config(state="normal"))
            self.root.after(0, lambda: self.entry.focus())

    def update_status(self, msg):
        self.root.after(0, lambda: self.status_var.set(msg))

    def on_close(self):
        self.status_var.set("[SYSTEM] Shutting down LLM queues and API...")
        self.root.update()
        
        # Stop queues gracefully
        if hasattr(self, 'chunk_queue'):
            self.chunk_queue.put(None)
            self.tts_worker_thread.join()
            
            self.audio_queue.put(None)
            self.audio_worker_thread.join()
            
        # Stop animations
        from livelink.animations.default_animation import stop_default_animation
        stop_default_animation.set()
        if hasattr(self, 'default_animation_thread') and self.default_animation_thread:
            self.default_animation_thread.join()
        
        pygame.quit()
        if hasattr(self, 'socket_connection'):
            self.socket_connection.close()

        # Kill API process
        if hasattr(self, 'api_process') and self.api_process:
            self.api_process.terminate()
            
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = ErwinApp(root)
    root.mainloop()
