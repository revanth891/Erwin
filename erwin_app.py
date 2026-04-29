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

# Suppress the cosmetic FFmpeg warning that pydub emits when probing the
# system; the project does not actually require avconv.
warnings.filterwarnings(
    "ignore",
    message="Couldn't find ffmpeg or avconv - defaulting to ffmpeg, but may not work"
)

from utils.llm.llm_initialiser import initialize_system
from utils.llm.turn_processing import process_turn
from config import BASE_SYSTEM_MESSAGE, get_llm_config

# Vector DB is optional. If the import fails the conversation loop simply
# runs without retrieved memory.
try:
    from utils.vector_db.vector_db import vector_db
except ImportError:
    vector_db = None


class ErwinApp:
    """
    Main application window.

    Owns the Tkinter window, the Flask backend subprocess, and the worker
    threads that drive the conversation pipeline. The interface thread
    never blocks: every long-running operation (initialisation, LLM
    streaming, TTS, animation) runs on a worker thread.
    """

    def __init__(self, root):
        # --- Window chrome -------------------------------------------------
        self.root = root
        self.root.title("ERWIN TERMINAL")
        self.root.configure(bg="black")
        self.root.geometry("700x500")

        # --- Spawn the audio-to-face Flask backend as a child process ------
        # Running it in a separate process insulates the UI from CUDA faults
        # and lets PyTorch use the GIL freely.
        script_dir = os.path.dirname(os.path.abspath(__file__))

        # On Windows, hide the extra console window the subprocess would
        # otherwise pop up. Has no effect on POSIX.
        startupinfo = None
        if os.name == 'nt':
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

        self.api_process = subprocess.Popen(
            [sys.executable, "erwin_all_in_one.py"],
            cwd=script_dir,
            startupinfo=startupinfo
        )

        # --- ASCII banner shown at the top of the window -------------------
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

        # --- Status line shown above the entry box ------------------------
        self.status_var = tk.StringVar(
            value="[SYSTEM] Starting API server and LLM queues... Please wait."
        )
        self.status_label = tk.Label(
            self.root,
            textvariable=self.status_var,
            font=("Courier", 10),
            bg="black",
            fg="#00FF41"
        )
        self.status_label.pack(pady=10)

        # --- Input area at the bottom of the window -----------------------
        self.input_frame = tk.Frame(self.root, bg="black")
        self.input_frame.pack(side="bottom", fill="x", pady=40, padx=40)

        self.prompt_label = tk.Label(
            self.input_frame,
            text="> ",
            font=("Courier", 16, "bold"),
            bg="black",
            fg="#00FF41"
        )
        self.prompt_label.pack(side="left")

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

        # Lock the entry until the backend finishes initialising. The
        # backend boot can take 10-20 seconds because the model has to load
        # onto the GPU and the LLM connection is being warmed up.
        self.entry.config(state="disabled")

        # Initialise the conversation pipeline on a worker thread so the
        # window remains responsive during boot.
        Thread(target=self.initialize_backend).start()

        # Capture the window-close button so we can shut down threads and
        # the backend subprocess cleanly.
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ----------------------------------------------------------------------
    # Backend bootstrap (runs on a worker thread)
    # ----------------------------------------------------------------------
    def initialize_backend(self):
        """Stand up queues, threads and the LLM connection.

        On success, unlocks the entry box and updates the status line. Any
        exception is surfaced to the user as an `[ERROR]` line in the
        status area rather than crashing the window.
        """
        try:
            # Single call that creates the LiveLink socket, queues, worker
            # threads and conversation history. See llm_initialiser.py.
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

            # Snapshot of the LLM config used for every turn. The system
            # message is rebuilt per turn inside process_turn() so this
            # dictionary only needs to be built once.
            self.llm_config = get_llm_config(system_message=BASE_SYSTEM_MESSAGE)

            # Hand control back to the UI thread.
            self.status_var.set("[SYSTEM] Ready! Chat with ERWIN.")
            self.root.after(0, lambda: self.entry.config(state="normal"))
            self.root.after(0, lambda: self.entry.focus())
        except Exception as e:
            self.status_var.set(f"[ERROR] Initialization Error: {e}")

    # ----------------------------------------------------------------------
    # Per-turn handler
    # ----------------------------------------------------------------------
    def on_submit(self, event):
        """Handle the user pressing Enter in the entry box."""
        text_input = self.entry.get().strip()
        if not text_input:
            return

        # Lock the entry for the duration of this turn so the user cannot
        # queue up a second turn before the first finishes streaming.
        self.entry.delete(0, tk.END)
        self.entry.config(state="disabled")
        self.status_var.set(f"[PROCESSING] Sending to LLM: '{text_input[:30]}...'")

        # Push the actual conversation work onto a worker thread so the
        # UI thread stays free to redraw and process events.
        Thread(target=self.process_text, args=(text_input,)).start()

    def process_text(self, text_input):
        """Run a single conversation turn end-to-end on a worker thread."""
        try:
            # process_turn flushes the queues, streams the LLM response into
            # chunk_queue, and persists the rolling and full chat histories.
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
            # Re-enable the entry box no matter how the turn ended.
            self.root.after(0, lambda: self.entry.config(state="normal"))
            self.root.after(0, lambda: self.entry.focus())

    def update_status(self, msg):
        """Marshal a status update back onto the Tkinter UI thread."""
        self.root.after(0, lambda: self.status_var.set(msg))

    # ----------------------------------------------------------------------
    # Shutdown
    # ----------------------------------------------------------------------
    def on_close(self):
        """Tear everything down cleanly when the window is closed."""
        self.status_var.set("[SYSTEM] Shutting down LLM queues and API...")
        self.root.update()

        # Sentinel-stop the worker threads. Each worker treats `None` as a
        # graceful shutdown signal and exits its main loop.
        if hasattr(self, 'chunk_queue'):
            self.chunk_queue.put(None)
            self.tts_worker_thread.join()

            self.audio_queue.put(None)
            self.audio_worker_thread.join()

        # Stop the idle animation loop.
        from livelink.animations.default_animation import stop_default_animation
        stop_default_animation.set()
        if hasattr(self, 'default_animation_thread') and self.default_animation_thread:
            self.default_animation_thread.join()

        # Release audio and network resources.
        pygame.quit()
        if hasattr(self, 'socket_connection'):
            self.socket_connection.close()

        # Terminate the Flask backend we spawned at launch.
        if hasattr(self, 'api_process') and self.api_process:
            self.api_process.terminate()

        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = ErwinApp(root)
    root.mainloop()
