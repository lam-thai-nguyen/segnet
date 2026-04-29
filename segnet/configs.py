import os


CAMVID = "./data/CamVid"
IMAGES_TRAIN_PATH = os.path.join(CAMVID, "train")
LABELS_TRAIN_PATH = os.path.join(CAMVID, "train_labels")
IMAGES_VAL_PATH = os.path.join(CAMVID, "val")
LABELS_VAL_PATH = os.path.join(CAMVID, "val_labels")
IMAGES_TEST_PATH = os.path.join(CAMVID, "test")
LABELS_TEST_PATH = os.path.join(CAMVID, "test_labels")
CLASS_RGB_PATH = os.path.join(CAMVID, "class_dict.csv")