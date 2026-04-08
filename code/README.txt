## Language as Data

This folder contains every code to execute several task. This is part of the final submission of Language as Data course.

There are two ways of running the code using jupyter notebook(ipynb files)
or using py files as indicated in guidelines. 

# Instructions for py: #
- get_all_documents contains code to pull 300 English tweets and 300 Indonesian tweet from API twitter. 
  The file then will be saved in csv and json format in folder result/twitter_search_results.

- evaluate_annotations contains code to do preprocessing text and dataset splitting into 3 term, it also contains code to execute the percentage agreement
and cohen's kappa of all manual annotated. It will read the data from annotations/annotations_en/annotated_en and annotations/annotations_id/annotated_id.

- run_all_analyses contains code to run word analyses (Babelnet and Wordcloud), to obtain sentiment pie charts and to obtain stylistic features. 

 
# Instructions for ipynb: #

The numbering on each notebooks indicates the step of whole task. 

- 1.scrapping_data notebook contains code to pull 300 English tweets and 300 Indonesian tweet from API twitter. 
The file then will be saved in csv and json format in folder result/twitter_search_results.

- 2.prepare_annotation_sheet notebook contains code to do the preprocessing text and dataset splitting into 3 terms for both Indonesian and English. 
The file will be saved in data/annotations_en or data/annotations_id. 

- 3.stylistic_features notebook contains a notebook to generate average typo per tweet. 
The code should be run entirely and the results will be imported as CSV. 
Then the average typo per tweet will be manually counted using excel for each language. 
It also contains some code to execute several stylistic features. 
It is reccomended to run this notebook on Google collab instead.

- 4.run_evaluation notebook contains code to execute the percentage agreement and cohen's kappa percentage of all manual annotated data. 
Reading the data from annotations/annotations_en/annotated_en and annotations/annotations_id/annotated_id.

- 5.word_analysis_babelnet contains code to execute definition and semantic relation of word 'vaccine'.

- 6.word_analysis_wordcloud notebook contains code to execute word clustering and wordcloud from 2 dataset which is English and Indonesian tweets dataset.

- 7.pie_chart sentiment notebook generate pie chart of manual annotated data for both languages. 
The  tsv files for reading the data are saved inside folder "data".

- 8.extract_statistic_twitter.ipynb is a Jupyter notebook to get some statistics for the tweets dataset such as average typo.

## Usage
To use this repository, first clone or download it to your local machine. Then, open the each  notebook according to its use listed above and follow the instructions provided in the notebooks.

## Requirements
To run everything, you will need to have the following installed on your local machine:
- Python 3
- Jupyter Notebook or any Python IDEs
- The required Python packages listed on each notebooks
