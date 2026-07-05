import os
import sys

if __name__ == "__main__":
    # Ensure src module can be found
    sys.path.append(os.path.abspath(os.path.dirname(__file__)))
    
    # Run the GUI
    os.system("python src/gui/upgraded_gui.py")
