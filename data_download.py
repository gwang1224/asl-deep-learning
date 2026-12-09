from roboflow import Roboflow
rf = Roboflow(api_key="g134M1y9l3ibqIO7i9xx")
project = rf.workspace("holeno").project("egohands-public-hand-only")
version = project.version(3)
dataset = version.download("yolov11")
                