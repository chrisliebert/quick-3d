// Copyright (C) 2016-2026 Chris Liebert

import java.awt.Color;
import java.awt.EventQueue;
import java.awt.GridLayout;
import java.awt.event.ActionEvent;
import java.awt.event.ActionListener;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;
import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.locks.Condition;
import java.util.concurrent.locks.ReentrantLock;

import javax.swing.JButton;
import javax.swing.JFileChooser;
import javax.swing.JFrame;
import javax.swing.JLabel;
import javax.swing.JOptionPane;
import javax.swing.JPanel;
import javax.swing.SwingUtilities;
import javax.swing.UnsupportedLookAndFeelException;
import javax.swing.border.EmptyBorder;
import javax.swing.filechooser.FileNameExtensionFilter;

public class ShaderDebuggerFrame extends JFrame implements ActionListener {
	private static final long serialVersionUID = 1L;

	private String glslangValidatorProgram = "glslangValidator";

	Quick3DThread quick3dThread = null;
	ReentrantLock lock = null;
	Condition ready = null;

	private boolean vertexShaderValid = false;
	private boolean fragmentShaderValid = false;

	private JPanel contentPane;
	JLabel lblLoadedData;
	JLabel lblVertexShader;
	JLabel lblFragmentShader;
	JButton btnLoadData;
	JButton btnSetVertexShader;
	JButton btnSetFragmentShader;
	private final JFileChooser fcData = new JFileChooser();
	private final JFileChooser fcVertexShader = new JFileChooser();
	private final JFileChooser fcFragmentShader = new JFileChooser();
	private JPanel panelData;
	private JPanel panelVertexShader;
	private JPanel panelFragmentShader;
	private String dataFilePath = null;
	private String vertexShaderFilePath = null;
	private String fragmentShaderFilePath = null;

	public JPanel getPanelVertexShader() {
		return panelVertexShader;
	}

	public JPanel getPanelFragmentShader() {
		return panelFragmentShader;
	}

	/**
	 * Launch the Shader Debugger frame.
	 */
	public static void main(String[] args) {
		EventQueue.invokeLater(() -> {
			try {
				ShaderDebuggerFrame frame = new ShaderDebuggerFrame();
				frame.setVisible(true);
			} catch (Exception e) {
				e.printStackTrace();
			}
		});
	}

	public boolean hasFilesSelected() {
		return panelData.getBackground().equals(Color.GREEN)
			&& panelVertexShader.getBackground().equals(Color.GREEN)
			&& panelFragmentShader.getBackground().equals(Color.GREEN);
	}

	/**
	 * Create the frame.
	 */
	public ShaderDebuggerFrame() {
		for (javax.swing.UIManager.LookAndFeelInfo info : javax.swing.UIManager.getInstalledLookAndFeels()) {
			if ("Nimbus".equals(info.getName())) {
				try {
					javax.swing.UIManager.setLookAndFeel(info.getClassName());
				} catch (ClassNotFoundException | InstantiationException | IllegalAccessException
						| UnsupportedLookAndFeelException e) {
					System.err.println("Unable to set look and feel");
					e.printStackTrace();
				}
				break;
			}
		}
		lock = new ReentrantLock();
		ready = lock.newCondition();

		fcData.setFileFilter(new FileNameExtensionFilter("3D Scene (.bin.gz, .bin, .q3d2.bin)", "gz", "bin"));
		fcVertexShader.setFileFilter(new FileNameExtensionFilter("GLSL Vertex Shader (.vert)", "vert"));
		fcFragmentShader.setFileFilter(new FileNameExtensionFilter("GLSL Fragment Shader (.frag)", "frag"));

		setTitle("Quick3D Shader Debugger");
		setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
		setBounds(100, 100, 600, 145);
		contentPane = new JPanel();
		contentPane.setBorder(new EmptyBorder(5, 5, 5, 5));
		setContentPane(contentPane);

		contentPane.setLayout(new GridLayout(0, 2, 0, 0));

		panelData = new JPanel();
		contentPane.add(panelData);
		panelData.setLayout(null);

		lblLoadedData = new JLabel("No data loaded");
		lblLoadedData.setBounds(10, 11, 267, 14);
		panelData.add(lblLoadedData);

		btnLoadData = new JButton("Load Data");
		btnLoadData.addActionListener(this);
		contentPane.add(btnLoadData);

		btnSetVertexShader = new JButton("Set Vertex Shader");
		btnSetVertexShader.addActionListener(this);

		panelVertexShader = new JPanel();
		panelVertexShader.addMouseListener(new MouseAdapter() {
			@Override
			public void mouseClicked(MouseEvent arg0) {
				if (null != getVertexShaderFilePath()) {
					setVertexShader(getVertexShaderFilePath());
					checkReady();
				}
			}
		});
		contentPane.add(panelVertexShader);
		panelVertexShader.setLayout(null);

		lblVertexShader = new JLabel("No vertex shader loaded");
		lblVertexShader.setBounds(10, 11, 267, 14);
		panelVertexShader.add(lblVertexShader);
		contentPane.add(btnSetVertexShader);

		btnSetFragmentShader = new JButton("Set Fragment Shader");
		btnSetFragmentShader.addActionListener(this);

		panelFragmentShader = new JPanel();
		panelFragmentShader.addMouseListener(new MouseAdapter() {
			@Override
			public void mouseClicked(MouseEvent arg0) {
				if (null != getFragmentShaderFilePath()) {
					setFragmentShader(getFragmentShaderFilePath());
					checkReady();
				}
			}
		});
		contentPane.add(panelFragmentShader);
		panelFragmentShader.setLayout(null);

		lblFragmentShader = new JLabel("No fragment shader loaded");
		lblFragmentShader.setBounds(10, 11, 267, 14);
		panelFragmentShader.add(lblFragmentShader);
		contentPane.add(btnSetFragmentShader);
	}

	public void setLoadButtonText(String text) {
		SwingUtilities.invokeLater(() -> btnLoadData.setText(text));
	}

	protected void checkReady() {
		if (vertexShaderValid && fragmentShaderValid && hasFilesSelected()) {
			lock.lock();
			try {
				ready.signal();
			} finally {
				lock.unlock();
			}
		}
	}

	@Override
	public void actionPerformed(ActionEvent e) {
		Object eventSource = e.getSource();
		if (eventSource == btnLoadData) {
			int returnVal = fcData.showOpenDialog(ShaderDebuggerFrame.this);
			if (returnVal == JFileChooser.APPROVE_OPTION) {
				File file = fcData.getSelectedFile();
				lblLoadedData.setText(file.getAbsolutePath());
				setDataFilePath(file.getAbsolutePath());
				panelData.setBackground(Color.GREEN);
				quick3dThread = new Quick3DThread(this);
				btnLoadData.setEnabled(false);
				checkReady();
			} else {
				System.err.println("Open command cancelled by user.");
			}
		} else if (eventSource == btnSetVertexShader) {
			int returnVal = fcVertexShader.showOpenDialog(ShaderDebuggerFrame.this);
			if (returnVal == JFileChooser.APPROVE_OPTION) {
				setVertexShader(fcVertexShader.getSelectedFile().getAbsolutePath());
				checkReady();
			} else {
				System.err.println("Open command cancelled by user.");
			}
		} else if (eventSource == btnSetFragmentShader) {
			int returnVal = fcFragmentShader.showOpenDialog(ShaderDebuggerFrame.this);
			if (returnVal == JFileChooser.APPROVE_OPTION) {
				setFragmentShader(fcFragmentShader.getSelectedFile().getAbsolutePath());
				checkReady();
			} else {
				System.err.println("Open command cancelled by user.");
			}
		}
	}

	public boolean validateShaderSource(String path) {
		return validateShaderSource(path, glslangValidatorProgram);
	}

	public boolean validateShaderSource(String path, String glslangValidator) {
		if (path == null) {
			return false;
		}
		ProcessBuilder builder = new ProcessBuilder(glslangValidator, path);
		builder.redirectErrorStream(true);
		try {
			Process process = builder.start();
			boolean noOutput = true;
			try (BufferedReader br = new BufferedReader(
				new InputStreamReader(process.getInputStream(), StandardCharsets.UTF_8)
			)) {
				String line;
				while ((line = br.readLine()) != null) {
					System.err.println(line);
					noOutput = false;
				}
			}
			int exitCode = process.waitFor();
			return exitCode == 0 && noOutput;
		} catch (InterruptedException e) {
			Thread.currentThread().interrupt();
			return false;
		} catch (IOException e) {
			JOptionPane.showMessageDialog(
				this,
				"glslangValidator not found in PATH: Please locate the executable",
				"Error",
				JOptionPane.ERROR_MESSAGE
			);
			JFileChooser glslangProgramChooser = new JFileChooser();
			int returnVal = glslangProgramChooser.showOpenDialog(this);
			if (returnVal == JFileChooser.APPROVE_OPTION) {
				File file = glslangProgramChooser.getSelectedFile();
				glslangValidatorProgram = file.getAbsolutePath();
				return validateShaderSource(path, glslangValidatorProgram);
			}
			return false;
		}
	}

	public void updateShaderStatusColor() {
		panelVertexShader.setBackground(vertexShaderValid ? Color.GREEN : Color.RED);
		panelFragmentShader.setBackground(fragmentShaderValid ? Color.GREEN : Color.RED);
	}

	public void setVertexShader(String absolutePath) {
		setVertexShaderFilePath(absolutePath);
		lblVertexShader.setText(absolutePath);
		vertexShaderValid = validateShaderSource(absolutePath);
		panelVertexShader.setBackground(vertexShaderValid ? Color.GREEN : Color.RED);
	}

	public void setFragmentShader(String absolutePath) {
		setFragmentShaderFilePath(absolutePath);
		lblFragmentShader.setText(absolutePath);
		fragmentShaderValid = validateShaderSource(absolutePath);
		panelFragmentShader.setBackground(fragmentShaderValid ? Color.GREEN : Color.RED);
	}

	public String getVertexShaderFilePath() {
		return vertexShaderFilePath;
	}

	public void setVertexShaderFilePath(String vertexShaderFilePath) {
		this.vertexShaderFilePath = vertexShaderFilePath;
	}

	public String getFragmentShaderFilePath() {
		return fragmentShaderFilePath;
	}

	public void setFragmentShaderFilePath(String fragmentShaderFilePath) {
		this.fragmentShaderFilePath = fragmentShaderFilePath;
	}

	public String getDataFilePath() {
		return dataFilePath;
	}

	public void setDataFilePath(String dataFilePath) {
		this.dataFilePath = dataFilePath;
	}

	public Condition getReadyCondition() {
		return ready;
	}

	public ReentrantLock getReadyLock() {
		return lock;
	}

	public void checkValid() {
		vertexShaderValid = validateShaderSource(vertexShaderFilePath);
		fragmentShaderValid = validateShaderSource(fragmentShaderFilePath);
	}
}
