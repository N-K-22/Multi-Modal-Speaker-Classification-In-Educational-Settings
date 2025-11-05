from text_processing import TextProcessing
from pydub import AudioSegment
import os
import sys
from moviepy import VideoFileClip
import pandas as pd

class AudioProcessing():
    def __init__(self):
        self.text_process = TextProcessing()
        self.dictionary_filename = self.text_process.dictionary_filenames
        self.dictionary_filename = []
    def get_filemapping(self,raw_audio):
        raw_name = raw_audio.split(".mp3",1)
        print(f"Raw Name: {raw_name}")
        name = raw_name[0].split("/",1)
        print(f"Name: {name}")
        raw_name_storage = "Preprocessed_Data/" + name[1] + ".xlsx"
        print(f"Raw Storage Name: {raw_name_storage}")
        processed_number = self.dictionary_filenames[raw_name_storage]
        print(f"Processed Number: {processed_number}")
        processed_name = "labeled_data/combined_" + str(processed_number) + "_processed_data.xlsx"
        print(f"Processed Name with filepath: {processed_name}")
        print(f"Transcript Titled: {name[1]}")
        print(f"Processing Labeled Data Number: {processed_number}")
        print(f"Processed File Name: {processed_name}")
        return raw_name_storage ,processed_number, processed_name

    def convert_starttime(self,timestamp):
        print(f"Timestamp : {timestamp}")
        time = timestamp.split(":",1)
        minutes = int(time[0])
        seconds = int(time[1])
        print(f"Minutes: {minutes}, Seconds: {seconds}")
        total_seconds = (minutes * 60) + seconds
        return total_seconds * 1000

    def convert_endtime(timestamp,ending):
        print(f"Timestamp : {timestamp}")
        if timestamp == "End":
            return "End"
        else:
            time = timestamp.split(":",1)
            minutes = int(time[0])
            seconds = int(time[1])
            print(f"Minutes: {minutes}, Seconds: {seconds}")
            total_seconds = (minutes * 60) + seconds
        return total_seconds * 1000

    def convert_mp4(filepath):
        print(f"Filepath to convert: {filepath}")
        video_clip = VideoFileClip(filepath)

        file = filepath.split(".",1)
        temp_filename = file[0].split("/",1)
        name = "audio_mp3/" + temp_filename[1] + ".mp3"
        print("New MP3 File Name: ", name)
        video_clip.audio.write_audiofile(name)

        video_clip.close()

    def update_transcripts(self,temp_audio_filename):
        raw_text_transcript_title, self.number , processed_text_transcript_title = self.get_filemapping(temp_audio_filename) #getting the raw transcript name
        print(f"Processed file Number: {self.number}, Raw File Name for Audio: {temp_audio_filename}, Transcript title: {processed_text_transcript_title} ") #printing out for visual verification
        df = pd.read_excel(processed_text_transcript_title, skiprows=0)
        self.label_speaker = []
        self.label_start = []
        self.label_end = []
        for index, row in df.iterrows():
            dictionary_stats = {}
            print(f"Row Number: {row}")
            print(f"Index:{index}") ###key to figure out which row is present, make sure that ### corresponds to position in list 
            dictionary_stats["Start Time in ms"] = self.convert_starttime(row['Start Time'])
            dictionary_stats["End Time in ms"] = self.convert_endtime(row['End Time'],temp_audio_filename)
            dictionary_stats["Speaker"] = row['Speaker Based On Transcript Labels']
            self.dictionary_segments.append(dictionary_stats)
            print(f"Segment Dictionary Component in List: {dictionary_stats}")
            self.label_speaker.append(row['Speaker Based On Transcript Labels'])
            self.label_end.append(row['End Time'])
            self.label_start.append(row['Start Time'])
        return processed_text_transcript_title
    
    def load_audio(self,temp_audio_filename):
        self.audio = AudioSegment.from_file(temp_audio_filename,format="mp3") #updates audio file format

    def audio_clip_setup(self):
        for i in range(len(self.dictionary_segments)):
            tag_segments = self.dictionary_segments[i]
            start_ms = tag_segments['Start Time in ms']
            TEMP_END = tag_segments['End Time in ms']
            speaker = tag_segments['Speaker']
            if TEMP_END == 'End':
                extracted_segment = self.audio[start_ms:]
            else:
                end_ms = int(tag_segments['End Time in ms'])
                extracted_segment = self.audio[start_ms:end_ms]
            
            extracted_segment.export(f"processed_audio/{self.number}/ROW{i}_SPEAKER{speaker}_SEGMENT.mp3")
            print(f"processed_audio/{self.number}/ROW{i}_SPEAKER{speaker}_SEGMENT.mp3")
        print("Finished Processing All Relevant Audio Clips with Corresponding Excel Sheet Based Transcripts")




if __name__ == "__main__":
    audio_process = AudioProcessing() #load in audio processing class
    #set  up the different files to utilize
    #process and set up the timings for it
    # create full audio
    #  create audio clips
    # visually inspect them
    pass
