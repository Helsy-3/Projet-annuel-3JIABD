#include <stdio.h>
#include <string.h>


double calculer_neurone_output(double *dot_vector, int vector_dimensions, double *weights_array, double *biais){
    double neurone_output = 0.0;
    for(int dot_dimension = 0; dot_dimension < vector_dimensions; dot_dimension++){
            neurone_output += dot_vector[dot_dimension] * weights_array[dot_dimension];
    }
    neurone_output += *biais;
    return neurone_output;
}


int train_basic_perceptron(
    double *X, /* double : un nombre décimal (ex. 2.5, 0.75, -1.2). */
    int *Y,
    int dataset_length,
    int vector_dimensions,
    double learning_rate,
    int epochs,
    double *weights,
    double *bias){
    
    for (int epoch = 0; epoch < epochs; epoch++){
        int total_errors = 0;
        
        for (int dot = 0; dot < dataset_length; dot++){
            int neurone_output = 0;          
            for (int dot_dimension = 0; dot_dimension < vector_dimensions; dot_dimension++){
                // on récupère un pointeur vers le début du point
                int dot_vector = &X[dot * vector_dimensions];
                neurone_output = calculer_neurone_output(dot_vector, vector_dimensions, weights, bias);
            } 
                
            int dot_prediction = 0;
            if(neurone_output >= 0){
                dot_prediction = 1;
            } else {
                dot_prediction = -1;
            }

            if (dot_prediction != Y[dot]){
                for (int dot_dimension = 0; dot_dimension < vector_dimensions; dot_dimension++){
                    weights[dot_dimension] += learning_rate * Y[dot] * X[dot * vector_dimensions + dot_dimension];
                }
            *bias += learning_rate * Y[dot];
            total_errors++;
            }
        }
        if (total_errors == 0)
            break;
    }

    // après l'entrainement, on veut savoir si le modèle est devenu performant
    int post_training_errors = 0;
    for (int dot = 0; dot < dataset_length; dot++){
        double neurone_output = *bias;
        for (int dot_dimension = 0; dot_dimension < vector_dimensions; dot_dimension++){
            neurone_output += X[dot * vector_dimensions + dot_dimension] * weights[dot_dimension];
        }

            int dot_prediction = 0;
            if(neurone_output >= 0){
                dot_prediction = 1;
            } else {
                dot_prediction = -1;
            }

        if (dot_prediction != Y[dot]){
            post_training_errors++;
        }

    }
    return post_training_errors;
}

// Sauvegarde les poids et le biais appris dans un fichier texte, pour les reutiliser plus tard
// sans avoir a ré-entrainer (meme principe que svm_sauvegarder() dans ETAPE4.svm.c).
int perceptron_sauvegarder(const char *chemin, double *weights, double bias, int n_features)
{
    FILE *f = fopen(chemin, "w");
    if (f == NULL)
        return -1;

    fprintf(f, "%d %.17g\n", n_features, bias);
    for (int j = 0; j < n_features; j++)
        fprintf(f, "%.17g ", weights[j]);
    fprintf(f, "\n");

    fclose(f);
    return 0;
}

int perceptron_charger(const char *chemin, double *weights, double *bias, int *n_features)
{
    FILE *f = fopen(chemin, "r");
    if (f == NULL)
        return -1;

    if (fscanf(f, "%d %lf", n_features, bias) != 2)
    {
        fclose(f);
        return -1;
    }
    for (int j = 0; j < *n_features; j++)
    {
        if (fscanf(f, "%lf", &weights[j]) != 1)
        {
            fclose(f);
            return -1;
        }
    }

    fclose(f);
    return 0;
}
