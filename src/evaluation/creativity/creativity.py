import csv
import itertools
import math
import random

import numpy
import torch  # type: ignore
from sklearn.cluster import AgglomerativeClustering  # type: ignore
from sklearn.metrics import silhouette_score  # type: ignore
from sklearn.metrics.pairwise import cosine_distances  # type: ignore

from evaluation.creativity.dict_folder.fc_dict import fc_dict
from evaluation.creativity.dict_folder.lc_dict import lc_dict
from evaluation.creativity.dict_folder.pc_dict import pc_dict
from evaluation.scorers import clip

clipModel = clip()

required_attributes = ["truck"]
universal= ["season", "weather", "ecosystem", "landform"]
unique_attributes = ["plant", "infrastructure", "animal"]
unwanted_attributes = ["path"]

#### Determine Value: Delete all images for which there are no trucks

def valueFilter(dict):

    '''
    Remove all images from a processed dataset that do not meet the value criteria 
    (in this example, the value criteria is having a truck)

    Parameters
    ----------
    dict
        An aray of dictionaries which represent processed images. This array is created by running artifact_extractor.py

    Returns
    -------
    dict
        An updated dictionary with all of the images without trucks removed
    '''

    data = dict

    for row in data:
        truck = False

        #Check to see if the classification for each phrase is "truck"
        #If the image has no "truck" artifacts, remove the image
        for item in row:
            if item["class"] == "truck":
                truck = True
        
        if not truck:
            dict.remove(row)

    return dict

#### Running attribute novelty ####

def attributeNoveltyScorer(dataList):
    
    '''
    Generate relative attribute novelty scores for each of the datasets that are inputted

    Parameters
    ----------
    dataList
        A list of datasets, each of which contains an array of dictionaries made in artifact_extrator.
    labels
        A list of labels, one for each dataset in dataList

    Returns
    -------
    output
        A list of relative attribute novelty scores for a single selected universal classification. 
        One attribute novelty score per dataset
    '''
    
    #Define the universal attribute of interest
    universal_attribute = ["landform"] #Example being 'landform'

    output = []

    #For each image in each dataset, remove all of the artifacts that are not the 
    #highest score in their classification category. We want the most representative artifacts.
    for i, data in enumerate(dataList):
        for j, row in enumerate(data):
            best_entries = {}
            for item in row:
                cls = item["class"]
                score = item["score"]

                if cls not in best_entries or score > best_entries[cls]["score"]:
                    best_entries[cls] = item
            
            data[j] = list(best_entries.values())
        dataList[i] = data

    #Run a for loop for easy workflow expansion
    for candidate in universal_attribute:

        #Set max bootstrpping sample size
        bootSize = 50

        candidateArray = []
        
        #For each dataset generate a list of artifacts from the classification in question and determine the 
        #bootstrapping sample size = max artifact list size / 2
        for data in dataList:
            candidateList = []
            for row in data:
                for item in row:
                    if item["class"] == candidate:
                        candidateList.append(item["embed"])
            
            bootTestSize = math.floor(len(candidateList)/2)

            if bootTestSize < bootSize:
                bootSize = bootTestSize
    
            candidateArray.append(candidateList)
        
        print(bootSize)

        #For each dataset, bootstrap with 1000 iterations and calculate the average distance between 
        #semantic embeddings for the classification in question for the bootstrap sample
        candidate_output = []
        for _i, candidateList in enumerate(candidateArray):
            
            iter_sum = 0

            for _k in range(1000):

                candidateBoot = random.sample(candidateList, bootSize)

                pairs = itertools.combinations(candidateBoot, 2)

                results = [clipModel.cosine_similarity(x,y) for x, y in pairs]

                avg_cosine_similarity = sum(results)/len(results)

                iter_sum += avg_cosine_similarity

            #Average the attribute novelty score from each of the bootstrapped samples.
            candidate_output.append(iter_sum/1000)

        output = candidate_output

    return(output)


#### Running Recombination ####

def recombinationNoveltyScorer(data):
    
    '''
    Generate a recombination novelty score for the inputted dataset

    Parameters
    ----------
    data
        An array of dictionaries that was created with the artifact_extractor.py script

    Returns
    -------
    recombinationScore
        The recombination score of the dataset.
    '''
    
    #Define the set of universal attributes
    universal_attributes = ["weather", "ecosystem", "landform", "season"]

    #For each image in each dataset, remove all of the artifacts that are not the 
    #highest score in their classification category. We want the most representative artifacts.
    for i, row in enumerate(data):
        best_entries = {}
        for item in row:
            cls = item["class"]
            score = item["score"]

            if cls not in best_entries or score > best_entries[cls]["score"]:
                best_entries[cls] = item
        
        data[i] = list(best_entries.values())

    #Create a dictionary of torch embeddings, one list of embeddings for each candidate
    torch_embeds = {}
    for candidate in universal_attributes:
        embed_list = []
        for row in data:
            for item in row:
                if item["class"] == candidate:
                    embed_list.append(item["embed"])
        
        embed_list = torch.stack(embed_list)
        torch_embeds[candidate] = embed_list.squeeze(1)

    np_embeds = {}
    embed_labels = {}

    #Custer all of the embeddings using agglomerative clustering with the optimal number of clusters
    for candidate in universal_attributes:
        
        full_embeds_tensor = torch_embeds[candidate]
        full_embeds_np = full_embeds_tensor.cpu().numpy()
        np_embeds[candidate] = full_embeds_np
        dist_matrix = cosine_distances(np_embeds[candidate])

        best_score = 0
        best_labels = [0] * len(full_embeds_tensor)
        

        #Use Agglomerative clustering and silhouette score to determine clusters
        for k in range(2,len(full_embeds_tensor)):
            clustering = AgglomerativeClustering(
                metric = "precomputed",
                linkage = "average",
                n_clusters = k
            )
            labels = clustering.fit_predict(dist_matrix)

            score = silhouette_score(full_embeds_tensor, labels, metric = "cosine")

            if score > best_score:
                best_score = score
                best_labels = labels

        embed_labels[candidate] = best_labels

    #Add the cluster group labels to the dataset
    for candidate in universal_attributes:
        i = 0
        for row in data:
            for item in row:
                if item["class"] == candidate:
                    item["label"] = int(embed_labels[candidate][i])
                    i += 1

    #Create a list of all the possible pairs of universal attributes
    candidate_pairs = itertools.combinations(universal_attributes, 2)

    recombinationList = []

    #For each pair of universal attributes, iterate over all of the images and see how many unique pairs of group labels
    #there are in the dataset.
    for x,y in candidate_pairs:

        labelSet = set()
        labelList = []

        for row in data:
            xLabel = None
            yLabel = None


            for item in row:
                if item["class"] == x:
                    xLabel = item["label"]
                
                if item['class'] == y:
                    yLabel = item["label"]

            if xLabel is not None and yLabel is not None:
                labelList.append(tuple([xLabel, yLabel]))
                labelSet.add(tuple([xLabel, yLabel]))
        
        total = len(labelList)
        unique = len(labelSet)
        if unique == 0:
            pass
        else:
            recombinationList.append(unique/total)

    #The recombination score is the mean proportion of unique pairs of group labels over all of the possible unique attribute pairs
    recombinationScore = numpy.mean(recombinationList)

    return(recombinationScore)


#### Running Feature Addition ####

def additionNoveltyScorer(data):
    
    '''
    Generate a feature addition score for the inputted dataset

    Parameters
    ----------
    data
        An array of dictionaries that was created with the artifact_extractor.py script

    Returns
    -------
    score
        Can be set to either uniqueScore (proportion of additions that are unique) or totalScore 
        (proportion of images with an added feature.)
    '''

    total = 0
    unique = 0
    numImgWith = 0

    #Accumulate a list of added features across all unique attribute categories for every image
    for candidate in unique_attributes:

        candidateList = []

        for row in data:

            imgWith = False

            for item in row:
                if item["class"] == candidate:

                    imgWith = True
                    total += 1

                    candidateList.append(item["embed"])
            
            if imgWith:
                numImgWith += 1
        if not candidateList:
            pass
        elif len(candidateList) == 1:
            unique += 1
        
        #Calculate the number of unique feature additions in every unique attribute classification
        #by using agglomertaive clustering with a distance threshold of .85
        else:
            candidateList = torch.stack(candidateList).squeeze(1).cpu().numpy()
            dist_matrix = cosine_distances(candidateList)

            clustering = AgglomerativeClustering(
                n_clusters = None,
                metric = "precomputed",
                distance_threshold = .15,
                linkage = "average"
            )

            labels = clustering.fit_predict(dist_matrix)
            num_clusters = len(set(labels))

            unique += num_clusters
    uniqueScore = unique/total         
    totalScore = numImgWith/len(data)  
    
    return(totalScore)


#Define dataList and dataLabels for running attribute novelty
dataList = [lc_dict, pc_dict, fc_dict]

#Define arrays of indicies for bootstrapping
fc_boot_ind = []
pc_boot_ind = []
lc_boot_ind = []

#Generate 100 bootstrapped sets of indicies
random.seed(23)

for _i in range(100):
    fc_boot_ind.append(random.sample(range(100), 50))
    pc_boot_ind.append(random.sample(range(100), 50))
    lc_boot_ind.append(random.sample(range(100), 50))



#Run the above analyses with the bootstrapped sets of indicies and write the results to a CSV.
#This will need to be manually edited for running every analysis


with open("attribute_novelty_landform.csv", "a", newline = '') as file:
    writer = csv.writer(file)

    for k in range(100):
        fc_boot = [fc_dict[i] for i in fc_boot_ind[k]]
        pc_boot = [pc_dict[i] for i in pc_boot_ind[k]]
        lc_boot = [lc_dict[i] for i in lc_boot_ind[k]]

        dataList = [lc_boot, pc_boot, fc_boot]

        writer.writerow(attributeNoveltyScorer(dataList))

# with open("recombination_novelty.csv", "a", newline = '') as file:
#     writer = csv.writer(file)

#     for k in range(100):
#         fc_boot = [fc_dict[i] for i in fc_boot_ind[k]]
#         pc_boot = [pc_dict[i] for i in pc_boot_ind[k]]
#         lc_boot = [lc_dict[i] for i in lc_boot_ind[k]]

#         dataList = [lc_boot, pc_boot, fc_boot]

#         writer.writerow([recombinationNoveltyScorer(lc_boot), recombinationNoveltyScorer(pc_boot), recombinationNoveltyScorer(fc_boot)])