import os

from PIL import Image  # type: ignore


def convert_png_to_jpg(folderPath):

    '''
    Convert images in a folder from .pngs to .jpgs.

    Parameter
    ---------
    folderPath
        The folder that houses png images for conversion to jpg images. 
    '''

    for file in os.listdir(folderPath):
        #define the path for the png image
        png_path = os.path.join(folderPath, file)

        #generate the file name/path of the jpg image
        jpg_filename = os.path.splitext(file)[0] + ".jpg"
        jpg_path = os.path.join(folderPath, jpg_filename)

        #Generate the jpg image
        with Image.open(png_path) as img:
            rgb_img = img.convert("RGB")
            rgb_img.save(jpg_path, "JPEG")
        
        #Remove the png image
        os.remove(png_path)

# convert_png_to_jpg("src/image_generation/forcedCreativityImages")
# convert_png_to_jpg("src/image_generation/promptedCreativityImages")
# convert_png_to_jpg("src/image_generation/lowCreativityImages")