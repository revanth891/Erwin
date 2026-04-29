"""
Bootstrap helpers for the LiveLink connection.

Opens the UDP socket bound to `127.0.0.1:11111` (the port Unreal
Engine's *Live Link Face* source listens on) and creates a
`PyLiveLinkFace` instance pre-zeroed across all 61 blendshape slots.
"""

# # livelink_init.py

import socket
from livelink.connect.pylivelinkface import PyLiveLinkFace, FaceBlendShape


UDP_IP = "127.0.0.1"
UDP_PORT = 11111

def create_socket_connection():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.connect((UDP_IP, UDP_PORT))
    return s

def initialize_py_face():
    py_face = PyLiveLinkFace()
    initial_blendshapes = [0.0] * 61
    for i, value in enumerate(initial_blendshapes):
        py_face.set_blendshape(FaceBlendShape(i), float(value))
    return py_face
