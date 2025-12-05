import subprocess
import os

def run_experiment(relative_script_path):
    print(f"\n--- Ejecutando experimento: {relative_script_path} ---")
    full_script_path = os.path.join(os.getcwd(), "experiments", relative_script_path)

    if not os.path.exists(full_script_path):
        print(f"Error: El archivo {full_script_path} no existe.")
        return

    try:
        # Para ejecutar el script de Python, el cwd debe ser el del script
        # para que pueda encontrar los archivos en base_code/ (ej. ../base_code/fer.json)
        subprocess.run(["python", os.path.basename(relative_script_path)], cwd=os.path.dirname(full_script_path), check=True)
        print(f"--- Experimento {relative_script_path} completado exitosamente ---")
    except subprocess.CalledProcessError as e:
        print(f"Error al ejecutar el experimento {relative_script_path}: {e}")
    except FileNotFoundError:
        print(f"Error: Asegúrate de que Python esté en tu PATH o que el script {relative_script_path} exista.")

if __name__ == "__main__":
    # Lista de experimentos a ejecutar
    experiments_to_run = [
        "data_augmentation/predict_data_augmentation.py",
        "regularization/predict_regularization.py",
        "architecture/predict_architecture.py",
        "lighting_contrast/predict_lighting_contrast.py",
        "saliency_maps/predict_saliency_maps.py"
    ]

    for script_path in experiments_to_run:
        run_experiment(script_path)

    print("\nTodos los experimentos de inferencia han sido lanzados. Revisa las ventanas de OpenCV para los resultados.")
