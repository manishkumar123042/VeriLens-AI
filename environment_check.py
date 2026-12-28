import importlib
for name in ['numpy','cv2','PIL','streamlit','pandas','kagglehub','tqdm']:
    print(name, importlib.import_module(name).__version__)
