import GMM
import glob
import cv2 as cv

# if __name__ == '__main__':
#     data_dir = r'./WavingTrees'
#     train_num = 450
#     gmm = GMM.GMM(data_dir=data_dir, train_num=train_num)
#     gmm.train()
#     print('train finished')
#     file_list = glob.glob(r'./WavingTrees/b*.bmp')[train_num:]
#     file_index = 0
#     for index, file in enumerate(file_list):
#         print('infering:{}'.format(file))
#         img = cv.imread(file)
#         img = gmm.infer(img)
#         cv.imwrite(r'./output/'+'%05d'%index+'.bmp', img)
#         index += 1

import GMM
import glob
import cv2
import os

if __name__ == '__main__':
    # Define separate directories for train and test data
    train_dir = r'./WavingTrees/train'  # Training images
    test_dir = r'./WavingTrees/test'    # Test images
    output_dir = r'./output'            # Results directory
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Get training images
    train_files = sorted(glob.glob(os.path.join(train_dir, '*.bmp')))
    train_num = len(train_files)  # Use all training images
    
    # Initialize GMM with training data
    gmm = GMM.GMM(data_dir=train_dir, train_num=train_num)
    
    # Train the model
    print('Training started...')
    gmm.train()
    print('Training completed')
    
    # Get test images
    test_files = sorted(glob.glob(os.path.join(test_dir, '*.bmp')))
    
    # Process each test image
    for index, file in enumerate(test_files):
        print(f'Processing: {file}')
        
        # Read and process image
        img = cv2.imread(file)
        if img is None:
            print(f"Warning: Could not read image {file}")
            continue
            
        result_img = gmm.infer(img)
        
        # Save result
        output_path = os.path.join(output_dir, f'{index:05d}.bmp')
        cv2.imwrite(output_path, result_img)
    
    print(f'All test images processed. Results saved to {output_dir}')