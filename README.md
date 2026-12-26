# Satellite image classifier

A CNN in PyTorch that looks at a satellite image and says what kind of land it shows, for example forest, river or highway. There are 10 classes.

This is a sample project.

![Example images](plots/random_samples.png)

## Data

10,000 images, 1,000 per class. 90% are used for training and 10% for validation. The images are not in this repo.

## Model

- 8 convolution layers with batch norm and dropout, then 2 linear layers
- random flips, 90 degree rotations and small color changes on the training images
- Adam, label smoothing, lower learning rate when the loss stops going down
- training stops when the accuracy does not get better for 18 epochs

## Result

98.0% accuracy on the 1,000 validation images. The best model was picked with the same images, so the number on new data can be a bit lower.

![Training curves](plots/training_curves.png)

Most mistakes are between classes that look alike, such as permanent crop and herbaceous vegetation.

![Confusion matrix](plots/confusion_matrix.png)

## Run it

```
pip install -r requirements.txt
shiny run app/app.py
```

Then open the link and upload an image. The trained model is in the `app` folder.

To train it again, put the images in `data/<class name>/` and run `satellite_cnn.ipynb`. The last part also needs a `test_data` folder with the test images.
