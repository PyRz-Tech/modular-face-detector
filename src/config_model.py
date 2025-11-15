from ultralytics import YOLO

class ConfigModel:
    _models = {}

    @classmethod
    def load_model(cls, name, file):
        if name not in cls._models:
            cls._models[name] = YOLO(file)

    @classmethod
    def get_model(cls, name):
        return cls._models.get(name)
