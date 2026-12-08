# README

1. pip install requirements.txt
2. Download the dataset from [RDD2022_released_through_CRDDC2022.zip](https://mega.nz/file/S4RmGRzB#pFFu1ImcdAPwtF9UdXm_l1WTM3KgyScHwCQiF5hqCo4).   
Dataset must NOT be extracted, and must be placed in the same directory as main.py
3. Run `python main.py --model "" --device "" --name""`, where model is required, device is optional, and name is optional.

Models tested and available at:
- [yolo26s.pt](https://mega.nz/file/PsJTUR5C#gtzxjDj9WC9wn0UI5-ZIpWsLttsWm6v2oHHU0q3nojI)
- [yolo26m.pt](https://mega.nz/file/XtpBRC5C#22YDNtXKT6-vtgRegTY94i2AhC0KO3GnIvepQ6xgBHQ)

Script for first run:

- CUDA (NVIDIA), for Windows (example for yolo26m):  
`pip uninstall torch` (If Torch installed)  
`pip install torch --index-url https://download.pytorch.org/whl/cu130 --no-cache-dir && python @config/y26m.txt`