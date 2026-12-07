from imports import *

def proj(x, desired_sum, min_value=0):
    """Projection of x onto the subspace"""
    current_sum = np.sum(x)
    factor = (current_sum - desired_sum)/len(x)
    projection = np.around(np.clip(x - factor, min_value, None))     
    
    return projection


def grad(init, y):
    return 2 * (y - init)

def post_processing_projection(noisy_degree_vector, target, steps, min_value):
    init = noisy_degree_vector.copy()

    xs = [init]
    

    for step in steps:
        xs_next = proj(xs[-1] -  step * grad(init=init, y=xs[-1])  , desired_sum=target  , min_value=min_value)
        xs = [xs_next]

    return xs


def min_l2_norm(noisy_degree_vector, number_of_steps, min_value):
    alpha = 0.01
    steps = [alpha] * number_of_steps

    desired_sum = int(
                max(
                    np.sum(noisy_degree_vector),
                    min_value * len(noisy_degree_vector)
                )
            )

    xs = post_processing_projection(
        noisy_degree_vector=noisy_degree_vector, 
        target=desired_sum, 
        steps=steps,
         min_value=min_value )

    new_edges = xs[-1]

    exceding_units = int(np.abs(desired_sum - np.sum(new_edges)))

    while exceding_units > 0:
       edges_different_0_pos = np.where(new_edges != min_value)[0]

       if len(edges_different_0_pos) >= exceding_units:
           # remoção 
           edges_w_picked = edges_different_0_pos[
            np.random.choice(len(edges_different_0_pos),
                             exceding_units, replace=False)
           ]
           exceding_units -= exceding_units
       else:
     
           #adição
           edges_w_picked = edges_different_0_pos[np.random.choice(len(edges_different_0_pos),
                                        len(edges_different_0_pos), replace=False)]

           exceding_units -= len(edges_different_0_pos)

       if desired_sum - np.sum(new_edges) < 0:
           new_edges[edges_w_picked] -= 1
       else:
            new_edges[edges_w_picked] += +1    
           
            
    return new_edges







