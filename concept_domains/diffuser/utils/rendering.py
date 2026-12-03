import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


class ObjectRearrangementRenderer:

    def __init__(self):
        self.n_shapes = 3
        self.obs_dim = 7 * self.n_shapes
        self.shape_type_idx = 3

    def composite(self, savepath, observations, conditions, dim=(1024, 256), **kwargs):
        """observations: batch x obs_dim"""
        ims_per_row = 2
        fig, axs = plt.subplots((observations.shape[0]//ims_per_row), ims_per_row, figsize=(15, 15))
        for ax, obs, cond in zip(axs.flat, observations, conditions):
            ax.set_xlim(-2,7)
            ax.set_ylim(-2,7)
            ax.set_title(cond)
            for shape_st_idx in range(0,len(obs),len(obs)//self.n_shapes): #each sample has n_shapes shapes
                shape = obs[shape_st_idx:shape_st_idx+len(obs)//self.n_shapes]
                shape_type = np.argmax(shape[-self.shape_type_idx:]) #argmax last 3 entries
                #plot based on shape type (cases)
                if shape_type == 0: #circle
                    pp = mpatches.Circle((shape[0], shape[1]), shape[2], color='#60D937')
                    ax.add_patch(pp)
                elif shape_type == 1: #triangle
                    pp = mpatches.RegularPolygon((shape[0], shape[1]), 3, radius=shape[2], orientation=shape[3], color='#FF42A1') #orientation radians
                    ax.add_patch(pp)
                elif shape_type == 2: #sqaure
                    pp = mpatches.Rectangle((shape[0], shape[1]), shape[2], shape[2], angle=shape[3]*(180/np.pi), color='#00A1FF')#[0], #angle degrees
                    ax.add_patch(pp)
        if savepath is not None:
            fig.tight_layout()
            fig.savefig(savepath)
            plt.close(fig)
            print(f'Saved samples to: {savepath}')
        return fig
