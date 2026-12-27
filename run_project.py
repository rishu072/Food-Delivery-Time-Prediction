"""Run the complete food-delivery prediction pipeline."""

import runpy 
from pathlib import Path 


if __name__ =="__main__":
    project_dir =Path (__file__ ).resolve ().parent 
    runpy .run_path (str (project_dir /"ActionableInsights.py"),run_name ="__main__")
