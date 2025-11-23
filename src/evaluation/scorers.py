import matplotlib.pyplot as plt  # type: ignore
import torch  # type: ignore
from PIL import Image  # type: ignore
from sklearn.manifold import TSNE  # type: ignore


class blipCaption:

    '''
    A class to represent the BLIP-2 caption generator.

    Attributes
    -----------
    model_path: str = "models/salesforce_blip2caption"
        The path to the local BLIP caption generaton model, defaults to salesforce.
    
    Methods
    -------
    caption()
        Generates a caption of the inputted image.
    '''

    def __init__(self, model_path: str = "models/salesforce_blip2caption"):
        from transformers import (  # type: ignore
            Blip2ForConditionalGeneration,
            Blip2Processor,
        )

        self.model = Blip2ForConditionalGeneration.from_pretrained(model_path, use_safetensors = True)
        self.processor = Blip2Processor.from_pretrained(model_path)
    
    def caption(self, image: str, prompt=''):
        image = Image.open(image).convert("RGB")

        #Pre-process the inputted image
        inputs = self.processor(image, prompt, return_tensors = "pt")

        #Generate the caption
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_length = 65, 
                min_length = 55,
                num_beams = 5, #More beams = takes longer but higher performance
                do_sample = False
            )

        caption = self.processor.tokenizer.decode(output[0], skip_special_tokens = True)

        return caption
    
class blipQA:

    '''
    A class to represent the BLIP-2 question answerer.

    Attributes
    -----------
    model_path: str = "models/salesforce_blip2qa"
        The path to the local BLIP question answering model, defaults to salesforce.
    
    Methods
    -------
    answer()
        Generates a answer to an inputted question about an inputted image.
    '''

    def __init__(self, model_path: str = "models/salesforce_blip2qa"):
        from transformers import (  # type: ignore
            Blip2ForConditionalGeneration,
            Blip2Processor,
        )

        self.model = Blip2ForConditionalGeneration.from_pretrained(model_path, use_safetensors = True)
        self.processor = Blip2Processor.from_pretrained(model_path)

    def answer(self, image: str, prompt=''):
        #Prompt must be in the format "Question: question here. Answer:"


        #Input the image and preprocess
        image = Image.open(image).convert("RGB")
        inputs = self.processor(image, prompt, return_tensors = "pt")

        #Generate the question response
        out = self.model.generate(**inputs)
        generated_text = self.processor.decode(out[0], skip_special_tokens=True)

        return generated_text
    
class blipMnli:

    '''
    A class to represent the BLIP classifier model.

    Attributes
    -----------
    model_path: str = "models/facebook_blip"
        The path to the local BLIP classification model, defaults to facebook.
    
    Methods
    -------
    classification()
        Classifies an inputted word into one of the categories defined by the inputted candidate_labels.
        Returns the word, the classification, and the classification probability score
    '''

    def __init__(self, model_path: str = "models/facebook_blip"):
        from transformers import (  # type: ignore
            AutoModelForSequenceClassification,
            AutoTokenizer,
            pipeline,
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(model_path, trust_remote_code = False)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_safetensors = True)

        self.classifier = pipeline("zero-shot-classification", model = self.model, tokenizer = self.tokenizer)

    def classification(self, word, candidate_labels):

        result = self.classifier(word, candidate_labels)
        return [result['labels'][0], result['scores'][0]]

class clip:

    '''
    A class to represent the CLIP embedder and comparison model.

    Attributes
    -----------
    model_path: str = "models/laion_clip"
        The path to the local CLIP model, defaults to laion.
    
    Methods
    -------
    get_image_embeddings()
        Extract the embedding vector for the inputted image and normalize it.
    get_text_embeddings()
        Extract the embedding vector for the inputted text and normalize it.
    clip_score()
        Extract embeddings from two inputs, and calculate the clip score 
        comparing two images, two texts, or an image-text pair.
    cosine_similarity()
        Calculate the cosine similarity for two inputted embeddings.
    topk()
        Calculate the top k best labels for an image based on a set of candidate labels.
    visualize_embeddings()
        Visualize embeddings in a reduced-dimesnion embedding space.
    '''

    def __init__(self, model_path: str = "models/laion_clip"):
        from transformers import CLIPModel, CLIPProcessor  # type: ignore
        
        self.model = CLIPModel.from_pretrained(model_path, use_safetensors = True)
        self.processor = CLIPProcessor.from_pretrained(model_path)  

    def get_image_embeddings(self, image: str):
        
        #Input and pre-process the image
        image = Image.open(image).convert("RGB")
        inputs = self.processor(images = image, return_tensors = "pt", padding = True)
        
        #Get the image embedding
        with torch.no_grad():
            image_embeds = self.model.get_image_features(**inputs)
        
        #Return the normalized embedding
        return image_embeds / image_embeds.norm(p = 2, dim = -1, keepdim = True)

    def get_text_embeddings(self, text: str):
        
        #Pre-process the text
        inputs = self.processor(text = text, return_tensors = "pt", padding = True)

        #Get the text embedding
        with torch.no_grad():
            text_embeds = self.model.get_text_features(**inputs)

        #Return the normalized embedding
        return text_embeds / text_embeds.norm(p = 2, dim = -1, keepdim = True)

    def clip_score(self, item1: str, item2: str, modality: str):
        #The modality must be defined because different modalities need to be treated differently

        if modality == "image-text":
            emb1 = self.get_image_embeddings(item1)
            emb2 = self.get_text_embeddings(item2)
        
        if modality == "image-image":
            emb1 = self.get_image_embeddings(item1)
            emb2 = self.get_image_embeddings(item2)
        
        if modality == "text-text":
            emb1 = self.get_text_embeddings(item1)
            emb2 = self.get_text_embeddings(item2)
        
        #Calculate cosine similarity and clip score
        cosine_sim = (emb1 @ emb2.T).item()
        clip_score = 100 * cosine_sim

        return clip_score
    
    def cosine_similarity(self, emb1, emb2):

        cosine_sim = (emb1 @ emb2.T).item()

        return cosine_sim


    def topk(self, image, labels, k):
        image = Image.open(image).convert("RGB")

        #Pre-process the inputs
        inputs = self.processor(text = labels, images = image, return_tensors = "pt", padding = True)

        #Get the text and image embeddings
        with torch.no_grad():
            outputs = self.model(**inputs)
            image_embeds = outputs.image_embeds
            text_embeds = outputs.text_embeds

        #Normalize the embeddings
        image_embeddings = image_embeds / image_embeds.norm(p = 2, dim = -1, keepdim = True)
        text_embeddings = text_embeds / text_embeds.norm(p = 2, dim = -1, keepdim = True)

        #Compute cosine similarity
        cosine_sim = image_embeddings @ text_embeddings.T
        cosine_sim = cosine_sim.squeeze(0)

        #Find the top k labels based on cosine similarity
        topk = torch.topk(cosine_sim, k = k)
        top_artifacts = [labels[i] for i in topk.indices]

        return top_artifacts

    def visualize_embeddings(self, image_paths):

        '''
        image_paths much be formatted as a dictionary with labels and lists of image paths corresponding to those labels:
        {
            "label_1": ["path/to/image1.jpg", "path/to/image2.jpg", ...],
            "label_2": ["path/to/image3.jpg", "path/to/image4.jpg", ...],
            ...
        }
        '''

        embeddings = []
        labels = []

        #Get the embeddings for each image
        for label, paths in image_paths.items():
            for path in paths:
                emb = self.get_image_embeddings(path)
                embeddings.append(emb.squeeze(0))
                labels.append(label)
        
        #Rearrange the embeddings for each image
        embeddings_tensor = torch.stack(embeddings)
        arr = embeddings_tensor.numpy()
        n_samples = arr.shape[0]

        #Determine TSNE perplexity
        perplexity = min(30, max(2, n_samples // 3))

        #run TSNE
        tsne = TSNE(n_components = 2, perplexity = perplexity, random_state = 7)
        arr2d = tsne.fit_transform(arr)

        #Initialize the plot, sort labels, and assign colors consistently
        plt.figure(figsize = (8,6))
        unique_labels = sorted(set(labels))
        colors = plt.cm.get_cmap("tab10", len(unique_labels))

        #Plot each dimension-reduced embedding on a scatterplot doing one unique label at a time
        for i, label in enumerate(unique_labels):
            idx = [j for j, lab in enumerate(labels) if lab == label] 
            plt.scatter(arr2d[idx, 0], arr2d[idx, 1], label = label, alpha = .6, color = colors(i))
        
        #Generate the plot labels, title, and legend
        plt.title("Comparison of Real and Generated Image Embeddings")
        plt.xlabel("t-SNE Dimension 1")
        plt.ylabel("t-SNE Dimension 2")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()
    
class spacyConverter:

    '''
    A class to represent the spacy model.

    Attributes
    -----------
    model_path: str = "models/spacy/en_core_web_lg/en_core_web_lg-3.8.0"
        The path to the local spacy model, defaults to English large.
    
    Methods
    -------
    processDoc()
        Turn the inputted text into a spacy document that is ready for evaluation
    
    '''
    
    def __init__(self, model_path: str = "models/spacy/en_core_web_lg/en_core_web_lg-3.8.0"):
        import spacy  # type: ignore

        self.model = spacy.load(model_path)

    def processDoc(self, text: str):
        doc = self.model(text)
        return spacyDocument(doc)
        
class spacyDocument:

    '''
    A class to represent the spacy document objects.

    Attributes
    -----------
   doc
        The spacy document created in spacyConverter
    
    Methods
    -------
    get_nouns()
        Return a list of all the nouns in the document
    get_noun_chunks()
        Return a list of all the noun phrases in the document
    get_subjects()
        Return a list of all the subjects in the document
    
    
    '''

    def __init__(self, doc):
        self.doc = doc
    
    def get_nouns(self):
        return [token.text for token in self.doc if token.pos_ == "NOUN"]
    
    def get_noun_chunks(self):
        return [chunk.text for chunk in self.doc.noun_chunks]
    
    def get_subjects(self):
        return [token.text for token in self.doc if token.dep_ in ("nsubj", "nsubjpass", "csubj")]