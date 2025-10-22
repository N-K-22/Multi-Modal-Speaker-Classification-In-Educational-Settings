import glob


dictionary_filenames = {}

preprocessed_files =  ['Preprocessed_Data/110.026.2018_Math1_Year2_20171113_Part1.xlsx', 'Preprocessed_Data/210.018_ELA1_Year1_20170216_Part1.xlsx', 'Preprocessed_Data/220.044_Math3_Year2_180412_Part1.xlsx', 'Preprocessed_Data/210.041_MathIC2_Year3_20190507.xlsx', 'Preprocessed_Data/210.018_Year 1_ELA3_20170403_Part2.xlsx', 'Preprocessed_Data/210.018_Year 1_Math2_20170403_Part1.xlsx', 'Preprocessed_Data/210.041_ELA3_Year3_20190208.xlsx', 'Preprocessed_Data/210.041_ELA1_Year1_20170224.xlsx', 'Preprocessed_Data/210.041_ELA3_Year1_20170414.xlsx', 'Preprocessed_Data/210.041_MATH2_Year1_20170413.xlsx', 'Preprocessed_Data/210.046_MATH1_Year2_171113.xlsx', 'Preprocessed_Data/210.041_Math3_Year3_20190501.xlsx', 'Preprocessed_Data/211.009_Year2_Math1_20190328.xlsx', 'Preprocessed_Data/110.026.2018_ELA2_Year2_20171114_Part2.xlsx', 'Preprocessed_Data/210.046_Year3_Math6_20180531.xlsx', 'Preprocessed_Data/210.041_MATH3_Year1_20170414.xlsx', 'Preprocessed_Data/220.044_Math2_Year1_20170424_Part2.xlsx', 'Preprocessed_Data/210.046_ELA2_Year2_171113.xlsx', 'Preprocessed_Data/310.076_Year2_Math1_Vid1_20171214.xlsx', 'Preprocessed_Data/220.044_MATH1_Year1_20170206_Part2.xlsx', 'Preprocessed_Data/110.026_MATH2_Year1_20170418.xlsx', 'Preprocessed_Data/210.018_Year 1_Math3_20170404_Part1.xlsx', 'Preprocessed_Data/211.009_Math1_Year1_20180402.xlsx', 'Preprocessed_Data/310.076_Year2_Math1_Vid2_20171214.xlsx', 'Preprocessed_Data/110.026_ELA1_Year1_20170417.xlsx', 'Preprocessed_Data/220.044_Math2_Year1_20170424_Part3.xlsx', 'Preprocessed_Data/220.044_Math1_Year2_171113_Part1.xlsx', 'Preprocessed_Data/110.026.2018_ELA2_Year2_20171114_Part3.xlsx', 'Preprocessed_Data/220.044_Math1_Year2_171113_Part2.xlsx', 'Preprocessed_Data/211.009_Year2_Math3_20190513.xlsx', 'Preprocessed_Data/310.076_Year2_Math1_Vid3_20171214.xlsx', 'Preprocessed_Data/210.041_ELA2_Year2_Part2_20171128.xlsx', 'Preprocessed_Data/210.041_MATH3_Part2_20180328.xlsx', 'Preprocessed_Data/310.076_Year2_MATH2_20180308.xlsx', 'Preprocessed_Data/110.026_ELA2_Year1_20170418.xlsx', 'Preprocessed_Data/220.044_Math1_Year1_20170206_Part1.xlsx', 'Preprocessed_Data/210.041_ELA2_Year2_Part1_20171128.xlsx', 'Preprocessed_Data/210.041_MATH3_Part1_20180328.xlsx', 'Preprocessed_Data/220.070_MATH2_Year1_20170501.xlsx', 'Preprocessed_Data/210.041_Math2_Year3_20190207.xlsx', 'Preprocessed_Data/210.018_ELA1_Year1_20170216_Part4.xlsx', 'Preprocessed_Data/110.026_MATH1_Year1_20170417.xlsx', 'Preprocessed_Data/210.041_MathIC1_Year3_20190502.xlsx', 'Preprocessed_Data/110.026.2018_ELA2_Year2_20171114_Part1.xlsx', 'Preprocessed_Data/220.044_Math2_Year1_20170424_Part1.xlsx', 'Preprocessed_Data/210.046_MATH2_YEAR2_180426.xlsx', 'Preprocessed_Data/110.026_ELA3_YEAR2_180418.xlsx', 'Preprocessed_Data/210.018_ELA1_Year1_20170216_Part3.xlsx', 'Preprocessed_Data/210.041_ELA2_Year3_20190207.xlsx', 'Preprocessed_Data/210.041_ELA2_Year1_20170227.xlsx', 'Preprocessed_Data/210.018_Year 1_Math2_20170403_Part2.xlsx', 'Preprocessed_Data/210.041_MATH2_20180320.xlsx', 'Preprocessed_Data/210.041_MathIC3_Year3_20190509.xlsx', 'Preprocessed_Data/211.009_Year2_Math2_20190424.xlsx', 'Preprocessed_Data/210.041_ELA1_Year2_20171031.xlsx', 'Preprocessed_Data/110.026.2018_Math1_Year2_20171113_Part2.xlsx', 'Preprocessed_Data/210.046_Year3_Math4_20190326.xlsx', 'Preprocessed_Data/210.046_Year3_Math2_20181128.xlsx', 'Preprocessed_Data/210.046_Year3_Math5_20190411.xlsx']
list_of_transcript_filenames = glob.glob("Preprocessed_Data/*.xlsx")
for i in range(len(list_of_transcript_filenames)):
    if list_of_transcript_filenames[i] != preprocessed_files[i]:
        print("early exit")
        break

for i in range(len(preprocessed_files)):
    dictionary_filenames[preprocessed_files[i]] = i 

print("Finished coding out a mapping system between things")
print(dictionary_filenames)


def get_filemapping(raw_audio):
    raw_name = raw_audio.split(".mp3",1)
    print(f"Raw Name: {raw_name}")
    name = raw_name[0].split("/",1)
    print(f"Name: {name}")
    raw_name_storage = "Preprocessed_Data/" + name[1] + ".xlsx"
    print(f"Raw Storage Name: {raw_name_storage}")
    processed_number = dictionary_filenames[raw_name_storage]
    print(f"Processed Number: {processed_number}")
    processed_name = "labeled_data/combined_" + str(processed_number) + "_processed_data.xlsx"
    print(f"Processed Name with filepath: {processed_name}")
    print(f"Transcript Titled: {name[1]}")
    print(f"Processing Labeled Data Number: {processed_number}")
    print(f"Processed File Name: {processed_name}")
    return raw_name_storage ,processed_number, processed_name

def convert_starttime(timestamp):
    print(f"Timestamp : {timestamp}")
    time = timestamp.split(":",1)
    minutes = int(time[0])
    seconds = int(time[1])
    print(f"Minutes: {minutes}, Seconds: {seconds}")
    total_seconds = (minutes * 60) + seconds
    return total_seconds * 1000
from pydub import AudioSegment
import os
import sys
def convert_endtime(timestamp,ending):
    print(f"Timestamp : {timestamp}")
    if timestamp == "End":
        # try:
        #     clip = AudioSegment.from_file(ending)
        #     total_seconds = clip.duration_seconds
        #     print(f"Total seconds: {total_seconds}")
        # except Exception as e:
        #     print(f"Error: {e}")
        #     sys.exit()
        return "End"
    else:
        time = timestamp.split(":",1)
        minutes = int(time[0])
        seconds = int(time[1])
        print(f"Minutes: {minutes}, Seconds: {seconds}")
        total_seconds = (minutes * 60) + seconds
    return total_seconds * 1000

from moviepy import VideoFileClip
def convert_mp4(filepath):
    print(f"Filepath to convert: {filepath}")
    video_clip = VideoFileClip(filepath)

    file = filepath.split(".",1)
    temp_filename = file[0].split("/",1)
    name = "audio_mp3/" + temp_filename[1] + ".mp3"
    print("New MP3 File Name: ", name)
    video_clip.audio.write_audiofile(name)

    video_clip.close()
import glob
raw = glob.glob("audio_mp4/*.mp4")
for i in range(len(raw)):
    convert_mp4(raw[i])

print("Successfully converted all files")#### code for one file to ensure it actually works
###imports
import glob
import pandas as pd
from pydub import AudioSegment
import os

labeled_data = glob.glob("labeled_data/*.xlsx") #list of labeled data present

raw_audio = glob.glob("audio_mp3/*.mp3") #get a list of all audios present



temp_audio_filename = raw_audio[0] #audio file name
raw_text_transcript_title, number , processed_text_transcropt_title = get_filemapping(temp_audio_filename) #getting the raw transcript name
print(f"Processed file Number: {number}, Raw File Name for Audio: {temp_audio_filename}, Transcript title: {processed_text_transcropt_title} ") #printing out for visual verification

#Initializing the lists to hold the start and end times along with the speaker present
label_speaker = []
label_start = []
label_end = []
dictionary_segments = []
#load in excel file:
df = pd.read_excel(processed_text_transcropt_title, skiprows=0)
for index, row in df.iterrows():
    dictionary_stats = {}
    print(f"Row Number: {row}")
    print(f"Index:{index}") ###key to figure out which row is present, make sure that ### corresponds to position in list 
    dictionary_stats["Start Time in ms"] = convert_starttime(row['Start Time'])
    dictionary_stats["End Time in ms"] = convert_endtime(row['End Time'],temp_audio_filename)
    dictionary_stats["Speaker"] = row['Speaker Based On Transcript Labels']
    dictionary_segments.append(dictionary_stats)
    print(f"Segment Dictionary Component in List: {dictionary_stats}")
    label_speaker.append(row['Speaker Based On Transcript Labels'])
    label_end.append(row['End Time'])
    label_start.append(row['Start Time'])



#load in audio file
print("Loading in Audio from file")
print(f"Audio Directory Filepath: {temp_audio_filename}")
audio = AudioSegment.from_file(temp_audio_filename,format="mp3")

for i in range(len(dictionary_segments)):
    tag_segments = dictionary_segments[i]
    start_ms = tag_segments['Start Time in ms']
    TEMP_END = tag_segments['End Time in ms']
    speaker = tag_segments['Speaker']
    if TEMP_END == 'End':
        extracted_segment = audio[start_ms:]
    else:
        end_ms = int(tag_segments['End Time in ms'])
        extracted_segment = audio[start_ms:end_ms]
    
    extracted_segment.export(f"processed_audio/{number}/ROW{i}_SPEAKER{speaker}_SEGMENT.mp3")
    print(f"processed_audio/{number}/ROW{i}_SPEAKER{speaker}_SEGMENT.mp3")

#### code for one file to ensure it actually works
###imports
import glob
import pandas as pd
from pydub import AudioSegment
#from pydub import AudioSegment

labeled_data = glob.glob("labeled_data/*.xlsx") #list of labeled data present

raw_audio = glob.glob("audio_mp3/*.mp3") #get a list of all audios present

for i in range(len(raw_audio)):

    temp_audio_filename = raw_audio[i] #audio file name
    raw_text_transcript_title, number , processed_text_transcropt_title = get_filemapping(temp_audio_filename) #getting the raw transcript name
    print(f"Processed file Number: {number}, Raw File Name for Audio: {temp_audio_filename}, Transcript title: {processed_text_transcropt_title} ") #printing out for visual verification

    #Initializing the lists to hold the start and end times along with the speaker present
    label_speaker = []
    label_start = []
    label_end = []
    dictionary_segments = []
    #load in excel file:
    df = pd.read_excel(processed_text_transcropt_title, skiprows=0)
    for index, row in df.iterrows():
        dictionary_stats = {}
        print(f"Row Number: {row}")
        print(f"Index:{index}") ###key to figure out which row is present, make sure that ### corresponds to position in list 
        dictionary_stats["Start Time in ms"] = convert_starttime(row['Start Time'])
        dictionary_stats["End Time in ms"] = int(convert_endtime(row['End Time'],temp_audio_filename))
        dictionary_stats["Speaker"] = row['Speaker Based On Transcript Labels']
        dictionary_segments.append(dictionary_stats)
        print(f"Segment Dictionary Component in List: {dictionary_stats}")
        label_speaker.append(row['Speaker Based On Transcript Labels'])
        label_end.append(row['End Time'])
        label_start.append(row['Start Time'])



    #load in audio file
    print("Loading in Audio from file")
    audio = AudioSegment.from_file(temp_audio_filename,format="mp3")

    for i in range(len(dictionary_segments)):
        tag_segments = dictionary_segments[i]
        start_ms = tag_segments['Start Time in ms']
        end_ms = tag_segments['End Time in ms']
        speaker = tag_segments['Speaker']
        extracted_segment = audio[start_ms:end_ms]
        if os.path.isdir(f"processed_audio/{number}"):
            extracted_segment.export(f"processed_audio/{number}/ROW{i}_SPEAKER{speaker}_SEGMENT.mp4")
        print(f"processed_audio/{number}/ROW{i}_SPEAKER{speaker}_SEGMENT.mp4")


print("Finished Processing All Relevant Audio Clips with Corresponding Excel Sheet Based Transcripts")
