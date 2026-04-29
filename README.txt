Implementation of SegNet: A Deep Convolutional Encoder-Decoder Architecture for Image Segmentation

Paper: https://arxiv.org/abs/1511.00561

***

Scope:
- Implement SegNet in PyTorch
- Train and evaluate SegNet on CamVid dataset using Pixel Accuracy (PA)

Data:
- Download from here: https://www.kaggle.com/datasets/carlolepelaars/camvid

File navigation:
- segnet/model.py: SegNet model (the final product)
- segnet/dataset.py: CamVid class, train_transform
- train.py: you only need to run this file to train the model and view inference
- utils.py: includes the components that are used in train.py 
- segnet.ipynb: The thinking process (lengthy but informative)
(View segnet.ipynb in Kaggle: https://www.kaggle.com/code/thaimeuu/segnet-implementation)
(View segnet.ipynb in NBViewer: https://nbviewer.org/github/lam-thai-nguyen/segnet/blob/main/segnet.ipynb)

My recommendation:
- View all .py files to see the structure (no understanding needed)
- Then view all the images and their caption (no understanding needed)
- If interested, view segnet.ipynb carefully (if you understand this file, you don't have to go back to understand *.py files)

View output images:
- Go to ./images/
- Refer to the image file name for its context

Further read:
- https://github.com/vinceecws/SegNet_PyTorch