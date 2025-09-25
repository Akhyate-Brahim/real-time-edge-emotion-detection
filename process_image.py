import cv2
import torch
import torch.nn.functional as F
import numpy as np
import argparse
import os
from emotion_detector import setup_emotion_detector, process_frame

def process_image(image_path, output_path):
    """Process a single image and save the result."""
    if not output_path:
        # Create default output name
        input_name = os.path.splitext(os.path.basename(image_path))[0]
        output_path = f"output_{input_name}.jpg"
        
    # Setup detector
    model, detector, transform, device, labels = setup_emotion_detector()
    
    # Read image
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Error: Could not read image {image_path}")
        return
    
    # Set input size for detector
    h, w = frame.shape[:2]
    detector.setInputSize((w, h))
    
    # Process the image
    processed = process_frame(frame, model, detector, transform, device, labels)
    
    # Save result
    cv2.imwrite(output_path, processed)
    print(f"Processed image saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect emotions in an image")
    parser.add_argument("image_path", help="Path to the input image")
    parser.add_argument("--output", "-o", help="Path to save the output image. If a directory, will save as 'output_<input_name>.jpg'")
    
    args = parser.parse_args()
    
    # Handle output path
    if args.output:
        if os.path.isdir(args.output):
            # If output is a directory, create filename based on input
            input_name = os.path.splitext(os.path.basename(args.image_path))[0]
            output_path = os.path.join(args.output, f"output_{input_name}.jpg")
        else:
            # Make sure output has an extension
            output_path = args.output if os.path.splitext(args.output)[1] else args.output + ".jpg"
    else:
        # Use default name in current directory
        input_name = os.path.splitext(os.path.basename(args.image_path))[0]
        output_path = f"output_{input_name}.jpg"
    
    process_image(args.image_path, output_path)