import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os  # Essential for fixing the "File Not Found" error

def generate_confusion_matrix_plot(csv_filename):
    try:
        # --- THE FIX: ROBUST FILE LOADING ---
        # 1. Get the folder where THIS script (plot.py) is actually located
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        # 2. Combine that folder with the filename to get the full absolute path
        file_path = os.path.join(script_dir, csv_filename)
        
        print(f"Reading data from: {file_path}")

        # 3. Load the data using the full path
        df = pd.read_csv(file_path)

        # Set the first column (True Tier) as the index so it doesn't get plotted as data
        df = df.set_index(df.columns[0])

        # --- EXPANDABILITY LOGIC ---
        # Calculate K (Dimension) automatically based on the number of rows
        k_dimension = len(df)

        # --- PLOTTING ---
        # Set styling to match the image
        sns.set_theme(context='notebook', style='white')
        
        # Dynamic figure size: scales up if K is larger
        base_size = 7
        if k_dimension > 5:
            base_size = 8
        elif k_dimension < 4:
            base_size = 5
            
        f, ax = plt.subplots(figsize=(base_size + 1, base_size))

        # Generate Heatmap
        sns.heatmap(
            df, 
            annot=True,     # Show numbers
            fmt='.2f',      # Format as 2 decimal places (0.91)
            cmap='Blues',   # Blue color scheme
            cbar=True,      # Show color bar
            linewidths=.5,  # Grid lines
            square=True,    # Force squares to be square shape
            ax=ax
        )

        # Titles and Labels
        ax.set_title(f"Confusion Matrix (K={k_dimension})", fontsize=16, pad=20)
        ax.set_ylabel('True Tier', fontsize=14)
        ax.set_xlabel('Predicted Tier', fontsize=14)

        # Cleanup tick labels
        ax.tick_params(axis='both', which='major', labelsize=12)
        plt.tight_layout()

        # Display
        print("Plot generated successfully.")
        plt.show()

    except FileNotFoundError:
        print(f"\nERROR: Could not find the file at: {file_path}")
        print("Make sure 'data.csv' is in the SAME FOLDER as 'plot.py'.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

# --- EXECUTION ---
if __name__ == "__main__":
    # You can change this filename if you rename your CSV
    generate_confusion_matrix_plot('data.csv')