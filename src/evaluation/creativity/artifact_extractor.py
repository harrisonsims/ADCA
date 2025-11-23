from evaluation.creativity.sentences import pc_sent, lc_sent, fc_sent
from evaluation.scorers import blipCaption, blipMnli, blipQA, clip, spacyConverter

blipCaptionModel = blipCaption()
blipQAModel = blipQA()
clipModel = clip()
converter = spacyConverter()
classifier = blipMnli()

def sentencizer(img_folder_path, new_path):
    
    '''
    Autonomously generate a description (caption) of each image in a folder.

    Parameters
    ----------
    img_folder_path
        The path of the folder that houses all of the images of interest
    new_path
        A name for a new document where the new list of generated captions will be generated.

    Note: We call these captions "sentences" so they are not confused with the 
    image prompts (captions) used for image generation.

    Note: All of the sentence documents will be generated in the creativity folder, 
    and after they are checked, they should be condensed to sentences.py
    '''

    #Begin writing the list of sentences document
    with open(new_path + ".py", "w") as f:
        f.write(new_path + " = [\n")

    #Iterate over all of the images in the folder
    for i in range(100):
        print(i)

        #Use BLIP to caption the model
        imagePath = img_folder_path + str(i) + ".jpg"
        sentence = blipCaptionModel.caption(imagePath)

        with open(new_path + ".py", "a") as f:
            f.write(f"     {repr(sentence)},\n")
    
    with open(new_path + ".py", "a") as f:
        f.write("]\n")

    return()

def dictionizer(img_base, sentenceImport, new_path):

    '''
    Take all of the image captions, extract artifacts, and return a list of dictionaries for each image.

    Parameters
    ----------
    img_base
        The base of each image path
    sentenceImport
        The appropriate list of image captions
    new_path
        A name for a new document where the new array of dictionaries should be written.
    '''

    #Define the set of candidates
    candidates = ["truck", "weather", "ecosystem", "landform", "path", "plant", "infrastructure", "animal"]


    #Define the complete path to the dictionary array document
    new_path = "src/evaluation/creativity/dict_folder/" + new_path

    #Begin writing the dictionary array document
    with open(new_path + ".py", "w") as f:
        f.write(new_path + " = [\n")

    #Iterating over every image caption
    for i in range(len(sentenceImport)):
        print(i)

        #Import the image and caption and convert the caption to a spacy document
        imagePath = img_base + str(i) + ".jpg"
        sentence = sentenceImport[i]
        doc = converter.processDoc(sentence)
        nouns = doc.get_noun_chunks()

        sentenceList = []

        #Classify all of the noun phrases as one of the pre-defined candidates with BLIP MNLI
        for noun in nouns:
            classification, score = classifier.classification(noun, candidates)

            if score < .35 or classification == "path": #Remove words with unsure scores or that are classified as path - often the road
                pass
            else:
                nounDict = {}

                nounDict["phrase"] = noun
                nounDict["class"] = classification
                nounDict["score"] = score
                nounDict["embed"] = clipModel.get_text_embeddings(noun) #Extract the artifact embedding with CLIP
                sentenceList.append(nounDict)
        
        #Query BLIP to see what seasaon it is in the image and get a single response
        season = blipQAModel.answer(imagePath, "Question: what is the season? Your options are winter, summer, spring, or fall. Answer with one word:").split()[-1]
        if season == "fall":
            season = "autumn"
        
        #Save the season as an artifact
        if season in ["spring", "summer", "autumn", "winter"]:
            
            seasonDict = {}

            seasonDict["phrase"] = season
            seasonDict["class"] = "season"
            seasonDict["score"] = 1
            seasonDict["embed"] = clipModel.get_text_embeddings(season) #Extract the artifact embedding with CLIP

            sentenceList.append(seasonDict)
        
        else:
            pass
        
        #Update the dictionary array document with each iteration
        with open(new_path + ".py", "a") as f:
            f.write("     [\n")
            for item in sentenceList:
                f.write(f"     {repr(item)},\n")
            f.write("     ],\n")
    
    with open(new_path + ".py", "a") as f:
        f.write("]\n")

    return()

#Example Usage
sentencizer("src/image_generation/forcedCreativityImages/FC_image_", "src/evaluation/creativity/fc_sent")
sentencizer("src/image_generation/promptedCreativityImages/PC_image_", "src/evaluation/creativity/pc_sent")
sentencizer("src/image_generation/lowCreativityImages/LC_image_", "src/evaluation/creativity/lc_sent")

dictionizer("tests/forcedCreativityImages/FC_image_", fc_sent, "fc_dict")
dictionizer("tests/promptedCreativityImages/PC_image_", pc_sent, "pc_dict")
dictionizer("tests/lowCreativityImages/LC_image_", lc_sent, "lc_dict")

