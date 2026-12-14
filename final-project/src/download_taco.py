from roboflow import Roboflow

import config


# reads the roboflow key from .env so it is not in the code
def read_api_key():
    env_file = config.PROJECT_DIR / ".env"
    if not env_file.exists():
        raise SystemExit("Create a file named .env in the project folder with this line:\n"
                         "ROBOFLOW_API_KEY=your_key_here")
    for line in env_file.read_text().splitlines():
        if line.startswith("ROBOFLOW_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("The .env file has no ROBOFLOW_API_KEY= line.")


def main():
    rf = Roboflow(api_key=read_api_key())
    project = rf.workspace(config.ROBOFLOW_WORKSPACE).project(config.ROBOFLOW_PROJECT)
    project.version(config.ROBOFLOW_VERSION).download("yolov8", location=str(config.RAW_TACO_DIR))
    print("TACO saved to", config.RAW_TACO_DIR)


if __name__ == "__main__":
    main()
