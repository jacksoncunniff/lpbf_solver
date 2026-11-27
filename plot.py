from postprocessing import visualize as vs
import matplotlib.pyplot as plt

fig, ax = vs.plot_velocity_streams("results/fields_50steps1.h5")
fig, ax = vs.plot_temp_h5("results/fields_50steps1.h5")
plt.show()
