#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include "utils.h"

// ETAPE 1 : trouver les centroïdes + clusters
void find_centroids(int K, int dataset_rows, int vector_dimensions, double dataset_array[dataset_rows][vector_dimensions], double centroids_array[K][vector_dimensions], int seed){
    srand(seed);

    int seen[dataset_rows];
    for (int i = 0; i < dataset_rows; i++){
        seen[i] = -1; // Au départ, aucune ligne n'a été choisie.
    }

    for (int i = 0; i < K; i++){
        int random_centroid;
        int is_already_selected;
        do {
            random_centroid = rand() % dataset_rows;
            is_already_selected = 0;
            for (int a = 0; a < i ; a++) {
                if (seen[a] == random_centroid){
                    is_already_selected = 1;
                    break;
                }
            }
        } while (is_already_selected == 1);

        seen[i] = random_centroid;
        // On copie ses coordonnées dans le tableau des centroïdes.
        for (int j = 0; j < vector_dimensions; j++){
            centroids_array[i][j] = dataset_array[random_centroid][j];
        }
    }
}


// Assigner les points du dataset au centroïde le plus proche en calculant la distance euclidienne de chaque point à chacun des centroïdes.
void assign_clusters(int K, int dataset_rows, int vector_dimensions, double dataset_array[dataset_rows][vector_dimensions], double centroids_array[K][vector_dimensions], int clusters_array[K][dataset_rows], int cluster_sizes[K]){
    for (int i = 0; i < K; i++){
        cluster_sizes[i] = 0;
    }
    for (int i = 0; i < dataset_rows; i++){
        int closest_centroid_index = find_closest_centroid(dataset_array[i], K, vector_dimensions, centroids_array);
        int dot_cluster_index = cluster_sizes[closest_centroid_index]; // On regarde combien de points sont déjà dans ce cluster
        clusters_array[closest_centroid_index][dot_cluster_index] = i; // On ajoute le point au cluster
        cluster_sizes[closest_centroid_index]++;                       // Le cluster contient maintenant un point de plus
    }
}

// Pour chaque cluster, la moyenne de tous les points devient le nouveau centroïde.
void update_centroids(int K, int dataset_rows, int vector_dimensions, double dataset_array[dataset_rows][vector_dimensions], int clusters_array[K][dataset_rows], int cluster_sizes[K], double centroids_array[K][vector_dimensions]){
    for (int cluster = 0; cluster < K; cluster++){ 
        if (cluster_sizes[cluster] == 0)
            continue; // Cluster vide : on garde l'ancien centroïde (sinon 0/0 = NaN)

        for (int dimension = 0; dimension < vector_dimensions; dimension++){ 
            double dimension_sum = 0.0;

            // Parcourir tous les points du cluster pour cette dimension
            for (int dot_index = 0; dot_index < cluster_sizes[cluster]; dot_index++){
                int dot_index_dataset = clusters_array[cluster][dot_index]; // Ajouter la coordonnée du point pour cette dimension
                double dot_dimension = dataset_array[dot_index_dataset][dimension];
                dimension_sum += dot_dimension;
            }

            double dimension_moyenne = dimension_sum / cluster_sizes[cluster]; // Calculer la moyenne de cette dimension
            centroids_array[cluster][dimension] = dimension_moyenne; // Mettre à jour la coordonnée du centroïde
        }
    }
}

/* ETAPE 2 : Calculer Gamma.
   On calcule la distance moyenne entre chaque centroïde et son voisin le plus proche.
   Puis on convertit cette distance en Gamma : gamma = 1 / (2 * sigma * sigma).
*/
double calculer_gamma(int K, int vector_dimensions, double centroids_array[K][vector_dimensions]){

    // Il faut au moins deux centroïdes.
    if (K < 2)
        return -1.0;

    double distances_sum = 0.0;

    for (int current_centroid = 0; current_centroid < K; current_centroid++){
        double min_neighbor_distance = INFINITY;

        for (int other_centroid = 0; other_centroid < K; other_centroid++){
            if (other_centroid == current_centroid)
                continue;

            double distance_carre = 0.0;

            // Calcul de la distance euclidienne au carré.
            for (int dimension = 0; dimension < vector_dimensions; dimension++){
                double difference = centroids_array[current_centroid][dimension] - centroids_array[other_centroid][dimension];
                distance_carre += difference * difference;
            }

            double neighbor_distance = sqrt(distance_carre);
            if (neighbor_distance < min_neighbor_distance){
                min_neighbor_distance = neighbor_distance;
            }
        }
        distances_sum += min_neighbor_distance;
    }

    // Distance moyenne entre les centroïdes et leurs voisins.
    double sigma = distances_sum / K;
    if (sigma <= 0.0)
        return -1.0;
        
    // Conversion de Sigma vers Gamma.
    double gamma = 1.0 / (2.0 * sigma * sigma);
    return gamma;
}

/* ETAPE 3 : Calculer la proximité d'un point par rapport à chaque centroïde avec RBF. */
void compute_dot_proximity_to_centroids(int vector_dimensions, double dot[vector_dimensions], int K, double centroids_array[K][vector_dimensions], double gamma, double dot_proximity_to_centroids[K]){
    
    for (int centroid = 0; centroid < K; centroid++){
        double distance_carre = 0.0;

        for (int dimension = 0; dimension < vector_dimensions; dimension++){
            double difference = dot[dimension] - centroids_array[centroid][dimension];
            distance_carre += difference * difference;
        }

        // Application de la fonction gaussienne du cours.
        // si gamma est faible, le point est noté comme proche du centre malgré la distance.
        // si gamma est élevé, la proximité chute rapidement dès que le point s'éloigne du centroïde.

        dot_proximity_to_centroids[centroid] = noyau_rbf(distance_carre, gamma);
        // le score est compris entre 0 et 1.
        // 0,8	    Le point est très proche du centroïde.
        // 0,5	    Le point est à une distance intermédiaire.
        // 0,1	    Le point est assez éloigné du centroïde.
    }
}


/* ETAPE 4 : Entrainer les poids rétro-activement */
void recursive_train_weights(int K, int dataset_length, int vector_dimensions, double dataset_array[dataset_length][vector_dimensions], double target_predictions[dataset_length], double centroids_array[K][vector_dimensions], double gamma, double weights[K], double learning_rate, int epochs){
    double dot_proximity_to_centroids[K];

    for (int epoch = 0; epoch < epochs; epoch++){

        for (int dot = 0; dot < dataset_length; dot++){
            compute_dot_proximity_to_centroids(
                vector_dimensions,
                dataset_array[dot],
                K,
                centroids_array,
                gamma,
                dot_proximity_to_centroids
            );

            double output = calculer_rbf_dot_output(
                K,
                dot_proximity_to_centroids,
                weights
            );

           
            double prediction_error = output - target_predictions[dot];
            double Loss = prediction_error * prediction_error; // au carré
            double derivee_Loss = 2 * prediction_error;

            for (int centroid = 0; centroid < K; centroid++){
                
                // Etape 3 : dérivée de output par rapport à ce poids.
                //
                //   output est calculé par calculer_rbf_dot_output() (utils.c) :
                //   output = w0 * p0 + w1 * p1 + w2 * p2 + ...     (w = weights, p = proximité au centroïde)
                //
                //   Exemple avec K = 3, et on dérive par rapport à w1 (centroid = 1) :
                //   output = w0 * p0  +  w1 * p1  +  w2 * p2
                //
                //   La dérivée d'une somme = la somme des dérivées de chaque terme :
                //   d(output)/d(w1) = d(w0 * p0)/d(w1)  +  d(w1 * p1)/d(w1)  +  d(w2 * p2)/d(w1)
                //
                //   - w0 * p0 : ne contient pas w1, c'est une constante pour w1 -> dérivée = 0
                //   - w2 * p2 : ne contient pas w1, c'est une constante pour w1 -> dérivée = 0
                //   - w1 * p1 : p1 est un nombre fixe (il dépend du point et du centroïde, pas du poids),
                //               donc c'est comme dériver 5 * x par rapport à x, ce qui donne 5     -> dérivée = p1
                //
                //   d(output)/d(w1) = 0 + p1 + 0 = p1
                //
                //   Donc pour n'importe quel centroïde : d(output)/d(weights[centroid]) = dot_proximity_to_centroids[centroid]
                //
                // Version détaillée (même calcul mathématique, gardée pour l'explication) :
                //
                //   double derivee_output_par_rapport_au_poids = dot_proximity_to_centroids[centroid];
                //
                //   // gradient : dit dans quel sens et à quel point le poids fait monter la loss.
                //   double gradient = derivee_Loss * derivee_output_par_rapport_au_poids;
                //
                //   // on fait un petit pas dans le sens inverse du gradient pour faire baisser la loss.
                //   weights[centroid] = weights[centroid] - (learning_rate * gradient);
                //
                // On garde l'ancienne écriture ci-dessous : elle multiplie dans l'ordre ((lr * 2) * erreur) * p,
                // alors que la version détaillée fait lr * ((2 * erreur) * p). En maths c'est pareil, mais les
                // arrondis des double diffèrent légèrement et, accumulés sur toutes les epochs, ils changent
                // les résultats (68,94 / 67,39 / 64,07 % avec l'ancienne écriture, 68,26 / 66,03 / 63,20 % avec la nouvelle).
                weights[centroid] -= learning_rate * 2.0 * prediction_error * dot_proximity_to_centroids[centroid];
            }
        }

    }
}

// Sauvegarde les centroides, le gamma et les poids appris dans un fichier texte, pour les reutiliser plus tard sans avoir a ré-entrainer (meme principe que svm_sauvegarder() dans ETAPE4.svm.c).
int rbf_sauvegarder(const char *chemin, double *centroids, double gamma, double *weights, int K, int vector_dimensions)
{
    FILE *f = fopen(chemin, "w");
    if (f == NULL)
        return -1;
    fprintf(f, "%d %d %.17g\n", K, vector_dimensions, gamma);
    for (int i = 0; i < K * vector_dimensions; i++)
        fprintf(f, "%.17g ", centroids[i]);
    fprintf(f, "\n");
    for (int i = 0; i < K; i++)
        fprintf(f, "%.17g ", weights[i]);
    fprintf(f, "\n");
    fclose(f);
    return 0;
}

int rbf_charger(const char *chemin, double *centroids, double *weights, int *K, int *vector_dimensions, double *gamma)
{
    FILE *f = fopen(chemin, "r");
    if (f == NULL)
        return -1;

    if (fscanf(f, "%d %d %lf", K, vector_dimensions, gamma) != 3)
    {
        fclose(f);
        return -1;
    }
    for (int i = 0; i < (*K) * (*vector_dimensions); i++)
        if (fscanf(f, "%lf", &centroids[i]) != 1)
        {
            fclose(f);
            return -1;
        }
    for (int i = 0; i < *K; i++)
        if (fscanf(f, "%lf", &weights[i]) != 1)
        {
            fclose(f);
            return -1;
        }

    fclose(f);
    return 0;
}
