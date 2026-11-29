from matplotlib import pyplot as plt

fig, plots = plt.subplots(2,3, figsize=(9, 4))

lengths = [.25,.5,1,2,4,8,16][::-1]
angular_a = [0.01291654106, 0.04741897404, 0.1262004549, 0.323944844, 0.8702197973, 1.498582241, 2.649387379]
plots[0,0].plot(lengths, angular_a, color="#2563EB")
plots[0,0].scatter(lengths, angular_a, s=20, color="#2563EB")
plots[0,0].set(
    xlabel="Bob Lengths",
    ylabel=r'Angular Acceleration $(rad/s^2)$',
    title="Maximum Angular Acceleration over Bob Length"
)

masses = [.25,.5,1,2,4,8,16][::-1]
angular_a = [1.5500892661950993, 1.379979703651469, 1.11658045285521, 1.0185725392248615, 0.8702197973, 0.6145900479788008, 0.43382081643254156]
resid = [0.007873994406920992, 0.0038743838732333558, 0.0018806638963757838, 0.0008942295752344259, 0.0004163195055037639, 0.00019434136341952256, 9.469975280825427e-05]
plots[1,0].plot(masses, angular_a, color="#2563EB")
plots[1,0].scatter(masses, angular_a, s=20, color="#2563EB")
plots[1,0].set(
    xlabel="Bob Mass",
    ylabel=r'Angular Acceleration $(rad/s^2)$',
    title="Maximum Angular Acceleration over Bob Mass"
)
fig.show()


links = [1,2,3,4,8][::-1]
angular_a = [1.010550902216565, 0.0008611045407526802, 0.0006150949941249526, 0.0004163195055037639, 1.7127631926366946]
resid = [0.001474900519730954, 0.8851231507357353, 0.8694297096304988, 0.8702197972944674, 0.00026475505220906886]
plt.plot(links, angular_a, color="#2563EB")
plt.scatter(links, angular_a, s=20, color="#2563EB")
plt.title("Maximum Angular Acceleration over Bob Count")
plt.xlabel("Bob Count")
plt.ylabel(r'Angular Acceleration $(rad/s^2)$')
plt.show()


a_cms = []
angular_a = []
resid = []
plt.plot(a_cms, angular_a, color="#2563EB")
plt.scatter(a_cms, angular_a, s=20, color="#2563EB")
plt.title("Maximum Angular Acceleration over Horizontal COM Displacement")
plt.xlabel("Horizontal Displacement (Fraction of Bob Length)")
plt.ylabel(r'Angular Acceleration $(rad/s^2)$')
plt.show()

b_cms = [0,.2,.4,.6,.8,1]
angular_a = [0, 0.9219821650309125, 1.544569796255927, 1.4098535716232883, 1.0313729044103828, 0.7391310735278545]
resid = [0, 0.0007543679502506964, 0.0007932066743068927, 0.0008132038848157989, 0.0008268661248764242, 0.0009741044548838146]
plt.plot(b_cms, angular_a, color="#2563EB")
plt.scatter(b_cms, angular_a, s=20, color="#2563EB")
plt.title("Maximum Angular Acceleration over Vertical COM Displacement")
plt.xlabel("Vertical Displacement (Fraction of Bob Length)")
plt.ylabel(r'Angular Acceleration $(rad/s^2)$')
plt.show()

dampings = [0,.2,.4,.6,.8,1]
angular_a = [1.544816176289568, 0.9781598969199322, 0.8026613216505709, 0.6669557186480162, 0.5605126854526679, 0.48450777760388325]
resid = [0.0007874599194324372, 0.0008432190260035943, 0.0008743425831307036, 0.000890840505303539, 0.0008985646565906405, 0.0009008978457243216]
plt.plot(dampings, angular_a, color="#2563EB")
plt.scatter(dampings, angular_a, s=20, color="#2563EB")
plt.title("Maximum Angular Acceleration over Damping Strength")
plt.xlabel("Damping Coefficient")
plt.ylabel(r'Angular Acceleration $(rad/s^2)$')
plt.show()
