import os
import torch


class GPU_Management():
    '''
    This class is to help with ensuring that the GPU usage is maximized.
    '''
    def get_freer_gpu():
        # Execute nvidia-smi command and parse output
        os.system('nvidia-smi -q -d Memory |grep -A4 GPU|grep Free > tmp')
        memory_available = [int(x.split()[2]) for x in open('tmp', 'r').readlines()]
        os.remove('tmp')  # Clean up temporary file
            
        if not memory_available:
            return None # No GPUs found or parsing error

        # Return the index of the GPU with the maximum free memory
        return memory_available.index(max(memory_available))

    def set_device(gpu_id):
        if gpu_id is not None: #more robust error checking
            torch.cuda.set_device(gpu_id)
        


if "__name__" == "__main__":
    #check to see if it returns the full information about the gpu
    manager = GPU_Management()
    free_gpu_index = manager.get_freer_gpu()
    if free_gpu_index == None:
        print("No GPUs Found")
    else:
        print(f"GPU Index: {free_gpu_index}")
        GPU_Management.set_device(free_gpu_index)
        print(f"New GPU Index set to {free_gpu_index}")
