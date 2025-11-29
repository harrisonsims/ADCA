import torch  # type: ignore
from diffusers import AutoPipelineForText2Image  # type: ignore
from promptedCreativityCaptionList import promptedCreativityCaptionList  # type: ignore

pipe = AutoPipelineForText2Image.from_pretrained("models/kandinsky", torch_dtype=torch.float32, safe_tensors = True)

def image_generator(prompt, pipeline):

    '''
    Output a generated image using the Kandinsky 2.2 image generator based on a given prompt and pipeline.

    Parameters
    ----------
    prompt
        The image generation prompt that is to be used.
    pipeline
        The specific image generation pipeline that is to be used.

    Returns
    -------
    image
        The generated image based on the specified prompt and pipeline.
    '''
    
    #Define the negative prompt, same for all generated images
    negative_prompt = "low quality, bad quality"

    #Generate the image
    image = pipeline(prompt=prompt, negative_prompt=negative_prompt, prior_guidance_scale=2.0, height=900, width=900).images[0]

    return(image)

#Example usage of the image_generator function:
#Iterate over every caption in promptedCreativityCaptionList and generate an image.
for k in range(len(promptedCreativityCaptionList)):

    #Define the caption
    caption = promptedCreativityCaptionList[k]

    #Call the function
    image = image_generator(caption, pipe)

    #Save the image to a defined folder
    filename = f"src/evaluation/promptedCreativityImages/PC_image_{k}.png"
    image.save(filename)

    print(k)


