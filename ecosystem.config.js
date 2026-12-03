module.exports = {
  apps: [
    {
      name: 'uniface',
      script: './scripts/start_server.sh',
      interpreter: '/bin/bash',
      cwd: __dirname,
      autorestart: true,
      watch: false,
      max_restarts: 10,
      restart_delay: 2000,
    },
  ],
};
