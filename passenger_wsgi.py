import sys
import os

# Pastikan direktori app ada di path
sys.path.insert(0, os.path.dirname(__file__))

# Import Flask app sebagai 'application' (wajib nama ini untuk Passenger)
from app import app as application
