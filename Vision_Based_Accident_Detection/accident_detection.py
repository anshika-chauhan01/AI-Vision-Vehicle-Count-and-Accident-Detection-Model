#!/usr/bin/env python3
"""
Vision-Based Accident Detection System
This script uses YOLOv8 to detect accidents in video footage or live camera feeds.
"""

from ultralytics import YOLO
import cv2
import pygame
import os
import sys

def main():
    # Initialize pygame mixer for alarm sound
    pygame.mixer.init()
    
    # Load the trained YOLO model
    print("Loading YOLO model...")
    model = YOLO('best.pt')
    print("Model loaded successfully!")
    
    # Configuration
    use_video_file = True  # Set to False for live camera feed
    video_path = "testing2.mp4"  # Change this to your video file
    confidence_threshold = 0.5
    
    # Choose input source
    if use_video_file:
        if not os.path.exists(video_path):
            print(f"Error: Video file '{video_path}' not found!")
            print("Available video files:")
            for file in os.listdir('.'):
                if file.endswith(('.mp4', '.avi', '.mov', '.mkv')):
                    print(f"  - {file}")
            return
        cap = cv2.VideoCapture(video_path)
        print(f"Using video file: {video_path}")
    else:
        cap = cv2.VideoCapture(0)  # Use default camera
        print("Using live camera feed")
    
    # Check if video/camera opened successfully
    if not cap.isOpened():
        print("Error: Could not open video source!")
        return
    
    # Load the alarm sound
    alarm_sound = pygame.mixer.Sound("alarm.wav")
    print("Alarm sound loaded!")
    
    # Create output directory
    output_folder = "runs/detect/outputs"
    os.makedirs(output_folder, exist_ok=True)
    
    # Get video properties for output video
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 20
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Define the codec and create a VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    output_video_path = os.path.join(output_folder, "output_video2.avi")
    output_video = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    
    print(f"Starting accident detection...")
    print(f"Output video will be saved to: {output_video_path}")
    print("Press 'q' to quit, 's' to save current frame")
    
    frame_count = 0
    accident_detected = False
    
    try:
        while cap.isOpened():
            # Read a frame from the video or camera
            success, frame = cap.read()
            
            if not success:
                print("End of video or camera feed lost")
                break
            
            frame_count += 1
            
            # Run YOLOv8 inference on the frame
            results = model(frame, conf=confidence_threshold)
            
            # Check for accidents in the current frame
            current_frame_accident = False
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        if box.conf[0] > confidence_threshold:
                            current_frame_accident = True
                            break
            
            # If accident detected in current frame
            if current_frame_accident:
                if not accident_detected:
                    print(f"🚨 ACCIDENT DETECTED at frame {frame_count}!")
                    accident_detected = True
                
                # Play alarm sound (only once per detection)
                if not pygame.mixer.get_busy():
                    alarm_sound.play()
                
                # Draw bounding boxes on the frame
                frame = results[0].plot()
            else:
                accident_detected = False
            
            # Write the frame to the output video
            output_video.write(frame)
            
            # Display the frame
            cv2.imshow("Accident Detection System", frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("Quitting...")
                break
            elif key == ord('s'):
                # Save current frame
                save_path = f"runs/detect/outputs/frame_{frame_count}.jpg"
                cv2.imwrite(save_path, frame)
                print(f"Frame saved to: {save_path}")
            
            # Print progress every 100 frames
            if frame_count % 100 == 0:
                print(f"Processed {frame_count} frames...")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        # Clean up
        cap.release()
        output_video.release()
        cv2.destroyAllWindows()
        print(f"Processing complete! Output saved to: {output_video_path}")

if __name__ == "__main__":
    main()
