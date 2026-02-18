This is the code for the single RBC tracking experiment, data analysis, and mathematical modeling.
I expect no one will ever use this in its entirety as you need some incredible specific and expensive equipment, but parts of this code may be useful.
Generally the experiment folder contains python code to control the stage of a zeiss microscope, control pressure output of a fluigent EZ flow pressure controller and capture images with a FLIR CCD. 
This is all integrated to image RBCs flowing through a microfluidic channel and use real time pressure control from a PID to maintain the cell in the center of the ROI and the z focal plane of a 20x objective. 
Along with this is the code to save these image stacks
The analysis folder contains all the functions to analyze these videos in the utils file performing object identification on the RBC, recoding centered images of the RBC for later CNN classification and calculating oxygenated and deoxygenated hemoglobin mass, cell volume at each frame. 
The two juypter note books will analyze single videos or a folder of videos.
In the analysis code a 3D convolutional neural net classifies 20 frame chunked segments as sickled or non-sickled. These .avi videos are saved into a tmp folder in your working directory as the analysis is performed. 
All the code to generate training data and train the model as well as the data I used for training, validation, and testing are in the CNN folder. The model was unfortunately too large for github.
Lastly in the model folder is the matlab code to fit the saturation data from each RBC was a system of PDEs describing the diffusion reaction equations for hemoglobin oxygen dissociation and hemoglobin polymer formation using models developed by Richardson et al 2020 and Cohen et al 2011. 
The raw saturation data is fit to the system of PDEs using fmincon to do a parameter sweep of the various rate constants and minimize error. 
