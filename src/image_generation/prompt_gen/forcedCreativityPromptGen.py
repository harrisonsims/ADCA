import itertools
import random

#Each caption will be: An image of a silver-grey pickup truck driving in [a biome] environment with [a landform] in the background in the [season] on a [weather] day. Including appropriate details like plants, animals, and buildings.

#Lists of each variation in the captions: biomes, landfroms, seasons, and weather
biomes = ["a beach", "a desert", "a forest", "a grassland", "a jungle", "an urban", "a rocky"]
landforms = ["a mountain", "a river", "an open sky", "hills", "a lake", ]
seasons = ["fall", "winter", "spring", "summer"]
weather = ["windy", "rainy", "cloudy", "foggy", "partly cloudy", "snowy", "sunny"]

#Generate 630 random combinations of the variations above choosing one entry from each list. Then randomly select 100 combinations
all_combos = list(itertools.product(biomes, landforms, seasons, weather))
hundred_combos = random.sample(all_combos,100)

#Create a list of 100 captions based on the chosen combinations and write them to a file storing the captions as a list.
caption_list = ["An image of a silver-grey open-bed present-day pickup truck driving in " + combo[0] + " environment with " + combo[1] + " in the background in the " + combo[2] + " on a " + combo[3] + " day. Including appropriate details like plants, animals, and buildings." for combo in hundred_combos]

with open("tests/forcedCreativityCaptionList.py", "w") as pyfile:
    pyfile.write("lines = [\n")
    for caption in caption_list:
        pyfile.write(f"    {repr(caption)}, \n")
    pyfile.write("]\n")