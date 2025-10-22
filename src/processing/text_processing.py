##food for thought of 
import sys
class TextProcessing():
    def __init__(self):
        self.previous_speaker = 0
    def get_speaker(self,content):
        speaker = 0
        split = content.split("(",1)
        print(split)
        if len(split) == 2:
            print("Speaker Present: " + split[0])
            if "Teacher" in split[0]:
                speaker = 0
            elif "Student" or "Child" in split[0]:
                speaker = 1
            elif "Speaker" or "Audio" in split[0]:
                speaker = 2
            else:
                speaker = self.previous_speaker
            print("Speaker Binary Encoding: " + str(speaker))
            self.previous_speaker = speaker
        else:
            if content[0] == "[":
                speaker = self.previous_speaker
            print("Speaker Binary Encoding: " + str(speaker))
        return speaker



    def get_start_timestamp(self,content):
        start_time = "abcd"
        if content == '\xa0':
            return " "
        split = content.split(")",1)
        print(f"Split = {split[0]}")
        if len(split) == 2:
            last_character = split[0][-1]
            if last_character.isdigit():
                temp = split[0]
                temp_starttime = temp.split("(",1)
                start_time = temp_starttime[1]
            else: ### if it is not a digit
                temp = split[1]
                temp_content = temp.split("(",1)
                print(f"Temp: {temp}")
                variable = temp_content[1]
                temp_start_time = variable.split(")",1)
                start_time = temp_start_time[0]
        else:
            temp_content = content.split("[")
            if len(temp_content) == 2:
                temp = temp_content[1].split("]",1)
                start_time = temp[0]
            else:
                temp = content.split(":",2)
                temp_contents = temp[0] + temp[1]
                time = temp_contents.split("(",1)
                start_time = time[1]
        print("Start Time Stamp: " + start_time )
        return start_time

    def get_raw_transcript(self,content):
        if content == '\xa0':
            return " "
        split_circle = content.split("):",1)
        split_square = content.split("]:",1)
        split_square_bracket_only = content.split("]",1)
        split_circle_bracket_only = content.split(")",1)
        right_bracket_only  = content.split("(",1)
        if len(split_circle) == 2:
            print(f"Transcript Circle Brackets: {split_circle[1]}")
            return split_circle[1]
        elif len(split_square) == 2:
            print("Transcript Square Brackets with Punctuation: " + split_square[1])
            return split_square[1]
        elif len(split_square_bracket_only) == 2:
            print(f"Transcript with Square Bracket Only: {split_square_bracket_only[1]}")
            return split_square_bracket_only[1]
        elif len(split_circle_bracket_only) == 2:
            print(f"Transcript with Circle Bracket Only: {split_circle_bracket_only[1]}")
            return split_circle_bracket_only[1]
        elif len(right_bracket_only) ==2:
            print(right_bracket_only)
            temp = right_bracket_only[1]
            print(temp)
            temp_colon = temp.split(":",2)
            print(temp_colon)
            return temp_colon[2]
        else:
            print(f"Error: {content}")
            sys.exit()

    def remove_inaudible_noise(self,content):
        possible_noise = content.split("[inaudible",1)
        if len(possible_noise) == 2:
            print(f"Noise: {possible_noise}")
            transcript_part_one = possible_noise[0]
            noise_removed = possible_noise[1].split("]",1)
            if len(noise_removed) == 2:
                if noise_removed[1] == '.':
                    return " "
                else:
                    transcript_noise_removed = transcript_part_one + noise_removed[1]
                    print(f"Transcript before Removal: {content}")
                    print(f"New Transcript: {transcript_noise_removed}")
                    return transcript_noise_removed
            else:
                return " " 
        
        else:
            return content

    def remove_crosstalk(self,content):
        possible_noise = content.split("[crosstalk",1)
        if len(possible_noise) == 2:
            print(f"Noise: {possible_noise}")
            transcript_part_one = possible_noise[0]
            noise_removed = possible_noise[1].split("]",1)
            if len(noise_removed) == 2:
                if noise_removed[1] == '.':
                    return " "
                else:
                    transcript_noise_removed = transcript_part_one + noise_removed[1]
                    print(f"Transcript before Removal: {content}")
                    print(f"New Transcript: {transcript_noise_removed}")
                    return transcript_noise_removed
            else:
                return " " 
        else:
            return content



import sys
previous_speaker = 0
def get_speaker(content):
    global previous_speaker
    speaker = 0
    split = content.split("(",1)
    print(split)
    if len(split) == 2:
        print("Speaker Present: " + split[0])
        if "Teacher" in split[0]:
            speaker = 0
        elif "Student" or "Child" in split[0]:
            speaker = 1
        elif "Speaker" or "Audio" in split[0]:
            speaker = 2
        else:
            speaker = previous_speaker
        print("Speaker Binary Encoding: " + str(speaker))
        previous_speaker = speaker
    else:
        if content[0] == "[":
            speaker = previous_speaker
        print("Speaker Binary Encoding: " + str(speaker))
    return speaker



def get_start_timestamp(content):
    start_time = "abcd"
    if content == '\xa0':
        return " "
    split = content.split(")",1)
    print(f"Split = {split[0]}")
    if len(split) == 2:
        last_character = split[0][-1]
        if last_character.isdigit():
            temp = split[0]
            temp_starttime = temp.split("(",1)
            start_time = temp_starttime[1]
        else: ### if it is not a digit
            temp = split[1]
            temp_content = temp.split("(",1)
            print(f"Temp: {temp}")
            variable = temp_content[1]
            temp_start_time = variable.split(")",1)
            start_time = temp_start_time[0]
    else:
        temp_content = content.split("[")
        if len(temp_content) == 2:
            temp = temp_content[1].split("]",1)
            start_time = temp[0]
        else:
            temp = content.split(":",2)
            temp_contents = temp[0] + temp[1]
            time = temp_contents.split("(",1)
            start_time = time[1]
    print("Start Time Stamp: " + start_time )
    return start_time

def get_raw_transcript(content):
    if content == '\xa0':
        return " "
    split_circle = content.split("):",1)
    split_square = content.split("]:",1)
    split_square_bracket_only = content.split("]",1)
    split_circle_bracket_only = content.split(")",1)
    right_bracket_only  = content.split("(",1)
    if len(split_circle) == 2:
        print(f"Transcript Circle Brackets: {split_circle[1]}")
        return split_circle[1]
    elif len(split_square) == 2:
        print("Transcript Square Brackets with Punctuation: " + split_square[1])
        return split_square[1]
    elif len(split_square_bracket_only) == 2:
        print(f"Transcript with Square Bracket Only: {split_square_bracket_only[1]}")
        return split_square_bracket_only[1]
    elif len(split_circle_bracket_only) == 2:
        print(f"Transcript with Circle Bracket Only: {split_circle_bracket_only[1]}")
        return split_circle_bracket_only[1]
    elif len(right_bracket_only) ==2:
        print(right_bracket_only)
        temp = right_bracket_only[1]
        print(temp)
        temp_colon = temp.split(":",2)
        print(temp_colon)
        return temp_colon[2]
    else:
        print(f"Error: {content}")
        sys.exit()

def remove_inaudible_noise(content):
    possible_noise = content.split("[inaudible",1)
    if len(possible_noise) == 2:
        print(f"Noise: {possible_noise}")
        transcript_part_one = possible_noise[0]
        noise_removed = possible_noise[1].split("]",1)
        if len(noise_removed) == 2:
            if noise_removed[1] == '.':
                return " "
            else:
                transcript_noise_removed = transcript_part_one + noise_removed[1]
                print(f"Transcript before Removal: {content}")
                print(f"New Transcript: {transcript_noise_removed}")
                return transcript_noise_removed
        else:
            return " " 
     
    else:
        return content

def remove_crosstalk(content):
    possible_noise = content.split("[crosstalk",1)
    if len(possible_noise) == 2:
        print(f"Noise: {possible_noise}")
        transcript_part_one = possible_noise[0]
        noise_removed = possible_noise[1].split("]",1)
        if len(noise_removed) == 2:
            if noise_removed[1] == '.':
                return " "
            else:
                transcript_noise_removed = transcript_part_one + noise_removed[1]
                print(f"Transcript before Removal: {content}")
                print(f"New Transcript: {transcript_noise_removed}")
                return transcript_noise_removed
        else:
            return " " 
    else:
        return content




import glob
import pandas as pd
list_of_transcript_filenames = glob.glob("Preprocessed_Data/*.xlsx")
print("List of Transcripts Pre-Processed: ", list_of_transcript_filenames)
transcript_content_based_on_filename = []
for i in range(len(list_of_transcript_filenames)):
    transcript = list_of_transcript_filenames[i]
    df = pd.read_excel(transcript, usecols=['Transcript'],skiprows=0) #or can replace usecols with teh index number
    #convert the dataframe in pandas to a list of documents
    #print(type(temp_transcript_content)) #debugging purposes
    df["Speaker Based On Transcript Labels"] = None
    df["Start Time"] = None
    transcript_content_based_on_filename.append(df)


print("Individual Transcripts with new labels")
print(len(transcript_content_based_on_filename))
for i in range(len(transcript_content_based_on_filename)):
    print("New Index")
    print(transcript_content_based_on_filename[i])

list_of_end_times = []
list_list = []
dictionary_filenames = {}
for j in range(len(transcript_content_based_on_filename)):
    transcript = transcript_content_based_on_filename[j]

    for index, row in transcript.iterrows():
        temp_transcript = str(row.Transcript)
        print(F"Pre-Processed Row Contents: {temp_transcript}")
        value = get_speaker(temp_transcript)
        print("Speaker Binary Encoding: " + str(value))
        start_timestamp = get_start_timestamp(temp_transcript)
        list_of_end_times.append(start_timestamp)
        raw_raw_transcript = get_raw_transcript(temp_transcript)
        raw_transcript = remove_inaudible_noise(raw_raw_transcript)    
        new_transcript = remove_crosstalk(raw_transcript)
        print(f"New Transcript: {new_transcript}")
        transcript_content_based_on_filename[j].at[index,'Transcript'] = new_transcript
        transcript_content_based_on_filename[j].at[index,'Speaker Based On Transcript Labels'] = value
        transcript_content_based_on_filename[j].at[index,'Start Time'] = start_timestamp
    list_list.append(list_of_end_times)
    filename = f"{j}_processed_data.xlsx"
    item = {filename:list_of_transcript_filenames[j]}
    dictionary_filenames.update(item)
    transcript_content_based_on_filename[j].to_excel(filename,index=False)

        


####removing the 2's and the then removing the blank transcripts --> all noise has been removed
import glob
import pandas as pd

pre_processed_data = glob.glob("*.xlsx")

#remove extraneous speakers
for i in range(len(pre_processed_data)):
    print(f"Removing extraneous speakers from file: {pre_processed_data[i]}")
    df = pd.read_excel(pre_processed_data[i],skiprows=0)
    df = df[df['Speaker Based On Transcript Labels'] < 2]
    df.to_excel(pre_processed_data[i],index=False)


print("Excel Spreadsheet DataFrames")
for i in range(len(pre_processed_data)):
    print(f"Removing extraneous speakers from file: {pre_processed_data[i]}")
    df = pd.read_excel(pre_processed_data[i])
    print(df)

for i in range(len(pre_processed_data)): 
    print(f"Removing white spaces from file:{pre_processed_data[i]}")
    df = pd.read_excel(pre_processed_data[i])
    df = df[df['Transcript'] != " "]
    df.to_excel(pre_processed_data[i],index=False)

for i in range(len(pre_processed_data)):
    print(f"Removing empty rows from file:{pre_processed_data[i]}")
    df = pd.read_excel(pre_processed_data[i])
    df = df[df['Transcript'] != None]
    df.to_excel(pre_processed_data[i],index=False)
    
for i in range(len(pre_processed_data)):
    print(f"Removing singular unicode rows from file:{pre_processed_data[i]}")
    df = pd.read_excel(pre_processed_data[i])
    df = df[df['Transcript'] != '\xa0' ]
    df.to_excel(pre_processed_data[i],index=False)


pre_processed_data.clear()
pre_processed_data = glob.glob('*.xlsx')

for i in range(len(pre_processed_data)):
    print(f"File: {pre_processed_data[i]}")
    df = pd.read_excel(pre_processed_data[i],skiprows=0)
    df = df[df['Transcript'].astype(str).str.strip() != '.']
    df.to_excel(pre_processed_data[i],index=False) 
###dropping empty rows
import numpy as np

for i in range(len(pre_processed_data)):
    df = pd.read_excel(pre_processed_data[i])
    df.replace('',np.nan,inplace=True)
    df.dropna(how='any',inplace=True)
    df.to_excel(pre_processed_data[i],index=False)


import pandas as pd
import glob

processed_files = glob.glob("processed_data/*.xlsx")



print("List of Transcripts Pre-Processed: ", processed_files)
transcript_content_based_on_filename = []
for i in range(len(processed_files)):
    transcript = processed_files[i]
    df = pd.read_excel(transcript, usecols=['Transcript'],skiprows=0) #or can replace usecols with teh index number
    #convert the dataframe in pandas to a list of documents
    #print(type(temp_transcript_content)) #debugging purposes
    df['End Time'] = None
    transcript_content_based_on_filename.append(df)
list_of_dataframes = []
for i in range(len(processed_files)): ####extracting all of the time stamps out
    list_of_end_times = []
    df = pd.read_excel(processed_files[i],skiprows=0)
    for index, row in df.iterrows():
        list_of_end_times.append(str(row['Start Time']))
        print(f"Extracted Start Time: {str(row['Start Time'])}")
    list_of_end_times.append("End")
    list_of_dataframes.append(list_of_end_times)

end_timestamp = ""
for i in range(len(processed_files)):
    transcript = pd.read_excel(processed_files[i])
    print(f"Original file name: {processed_files[i]}")
    for index,row in transcript.iterrows():
        print(f"Index value: {index}")
        end_timestamp = list_of_dataframes[i][index+1]
        transcript.at[index,'End Time'] = end_timestamp
    temp = processed_files[i].split("/",1)
    name = temp[0] + "/combined_" + temp[1]
    print(f"New Filename: {name}")
    transcript.to_excel(name,index=False)

